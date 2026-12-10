from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from valediction.data_types.data_types import DataType
from valediction.dictionary.helpers import (
    _get_required_header,
    _is_missing,
    _norm_header_map,
    _parse_int,
    _parse_truthy,
    _row_is_blank,
)
from valediction.dictionary.integrity import REQUIRED_SHEETS
from valediction.dictionary.model import Column, Dictionary, Table
from valediction.exceptions import DataDictionaryError, DataDictionaryImportError
from valediction.support import (
    _normalise,
    _strip,
    list_as_bullets,
    parse_delimited_list,
)


@dataclass
class _ColumnInputs:
    table_name: str
    column_name: str
    order_int: int
    data_type: DataType
    length_int: int | None
    vocabulary: list[str] | None
    primary_key_int: int | None
    foreign_key_target: list[str] | None
    description: str | None
    has_enumerations: bool
    required: bool
    row_context: str


def _parse_required_flag(row: pd.Series, header: str | None, row_context: str) -> bool:
    if header is None or _is_missing(row[header]):
        return False

    value = str(row[header]).strip()
    if value.upper() != "Y":
        raise DataDictionaryImportError(
            f"{row_context}: Required must be 'Y' or blank (got {value!r})."
        )
    return True


class ExcelDataDictionary:
    def __init__(self, filepath: str | Path):
        self.path = Path(filepath)
        self.excel_file: pd.ExcelFile | None = None
        self.sheet_map: dict[str, str] = {}

        # parsed artefacts
        self.details: dict[str, Any] = {}
        self.table_metadata: dict[str, str | None] = {}
        self.enumerations: dict[tuple[str, str], dict[Any, Any]] = {}
        self.enum_flags: set[tuple[str, str]] = set()
        self.table_columns: dict[str, list[Column]] = {}
        self.tables: list[Table] = []

    # Public API
    def to_dictionary(self) -> Dictionary:
        self._open_workbook()
        try:
            self._load_sheet_map()
            self._parse_details()
            self._parse_tables()
            self._parse_enumerations()
            self._parse_columns()
            self._validate_enum_flags()
            self._build_tables()
            self._validate_foreign_keys()
            self.excel_file.close()

            return Dictionary(
                name=(self.details.get("name") or None),
                tables=self.tables,
                organisations=(self.details.get("organisations") or None),
                version=(self.details.get("version") or None),
                version_notes=(self.details.get("version_notes") or None),
                inclusion_criteria=(self.details.get("inclusion_criteria") or None),
                exclusion_criteria=(self.details.get("exclusion_criteria") or None),
                imported=True,
            )
        except Exception as error:
            self.excel_file.close()
            raise error

    # Import & Helpers
    def _resolve_table_name(self, name: str) -> str | None:
        """Return the canonical table name as it appears in Tables sheet (or None)."""
        target = _normalise(name)
        return next(
            (t for t in self.table_metadata.keys() if _normalise(t) == target), None
        )

    def _open_workbook(self) -> None:
        if not self.path.exists():
            raise DataDictionaryImportError(f"File not found: {self.path}")
        try:
            self.excel_file = pd.ExcelFile(self.path, engine="openpyxl")
        except Exception as e:
            raise DataDictionaryImportError(
                f"Unable to open Excel file {self.path}: {e}"
            ) from e

    def _load_sheet_map(self) -> None:
        assert self.excel_file is not None
        self.sheet_map = {
            sheet_name.strip().lower(): sheet_name
            for sheet_name in self.excel_file.sheet_names
            if isinstance(sheet_name, str)
        }
        missing = sorted(REQUIRED_SHEETS - set(self.sheet_map))
        if missing:
            raise DataDictionaryImportError(
                "Missing sheet(s): "
                + ", ".join(missing)
                + f". Found sheets: {', '.join(self.excel_file.sheet_names)}"
            )

    def _read_sheet(self, key: str, **kwargs: Any) -> pd.DataFrame:
        assert self.excel_file is not None
        if key not in self.sheet_map:
            raise DataDictionaryImportError(f"Sheet {key!r} not found in workbook.")
        kwargs.setdefault("keep_default_na", False)
        return pd.read_excel(self.excel_file, sheet_name=self.sheet_map[key], **kwargs)

    # Parse Details
    def _parse_details(self) -> None:
        details_df = self._read_sheet(
            "details", header=None, dtype=str, keep_default_na=False
        )
        keys = {
            "name": "name",
            "organisation(s)": "organisations",
            "version": "version",
            "version notes": "version_notes",
            "inclusion criteria": "inclusion_criteria",
            "exclusion criteria": "exclusion_criteria",
        }
        self.details = {v: None for v in keys.values()}
        for _, row in details_df.iterrows():
            if len(row) < 2 or not isinstance(row.iloc[0], str):
                continue
            key_norm = row.iloc[0].strip().lower()
            if key_norm in keys:
                self.details[keys[key_norm]] = row.iloc[1] or None

    # Parse Tables
    def _parse_tables(self) -> None:
        tables_df = self._read_sheet("tables", dtype=str, keep_default_na=False)
        header_map = _norm_header_map(tables_df.columns)
        table_col_header = _get_required_header(header_map, "table")
        description_col_header = _get_required_header(header_map, "description")

        meta: dict[str, str | None] = {}
        seen: set[str] = set()

        for _, row in tables_df.iterrows():
            if _is_missing(row[table_col_header]):
                continue

            table_name = _strip(str(row[table_col_header]))
            table_description = (
                None
                if _is_missing(row[description_col_header])
                else str(row[description_col_header])
            )

            key = _normalise(table_name)
            if key in seen:
                raise DataDictionaryImportError(
                    f"Duplicate table '{table_name}' in Tables sheet."
                )
            seen.add(key)
            meta[table_name] = table_description

        if not meta:
            raise DataDictionaryImportError(
                "Data Dictionary sheet 'Tables' contains no table rows."
            )
        self.table_metadata = meta

    # Parse Enumerations
    def _parse_enumerations(self) -> None:
        enums_df = self._read_sheet("enumerations", dtype=str)
        header_map = _norm_header_map(enums_df.columns)
        table_col_header = _get_required_header(header_map, "table")
        column_col_header = _get_required_header(header_map, "column")
        code_col_header = _get_required_header(header_map, "code")
        name_col_header = _get_required_header(header_map, "name")

        enum_map: dict[tuple[str, str], dict[Any, Any]] = {}
        for _, row in enums_df.iterrows():
            if (
                _is_missing(row[table_col_header])
                or _is_missing(row[column_col_header])
                or _is_missing(row[code_col_header])
            ):
                continue
            table_name = _strip(str(row[table_col_header]))
            column_name = _strip(str(row[column_col_header]))
            resolved_table = self._resolve_table_name(table_name) or table_name
            enum_key = (_normalise(resolved_table), _normalise(column_name))
            enum_map.setdefault(enum_key, {})
            enum_map[enum_key][row[code_col_header]] = row[name_col_header]

        self.enumerations = enum_map

    # Parse Columns
    def _parse_columns(self) -> None:
        columns_df, header_map = self._prepare_columns_sheet()
        (
            table_col_header,
            column_col_header,
            order_col_header,
            data_type_col_header,
            length_col_header,
            vocabulary_col_header,
            enumeration_flag_col_header,
            primary_key_col_header,
            foreign_key_col_header,
            description_col_header,
            required_col_header,
        ) = self._columns_headers(header_map)

        self.table_columns = {t: [] for t in self.table_metadata}
        errors: list[str] = []

        for idx, row in columns_df.iterrows():
            if _row_is_blank(row, (table_col_header, column_col_header)):
                continue
            try:
                inputs = self._extract_column_inputs(
                    idx=idx,
                    row=row,
                    table_col_header=table_col_header,
                    column_col_header=column_col_header,
                    order_col_header=order_col_header,
                    data_type_col_header=data_type_col_header,
                    length_col_header=length_col_header,
                    vocabulary_col_header=vocabulary_col_header,
                    enumeration_flag_col_header=enumeration_flag_col_header,
                    primary_key_col_header=primary_key_col_header,
                    foreign_key_col_header=foreign_key_col_header,
                    description_col_header=description_col_header,
                    required_col_header=required_col_header,
                )
            except DataDictionaryImportError as e:
                errors.append(str(e))
                continue

            try:
                column_obj = self._make_column(inputs)
            except DataDictionaryError as e:
                errors.append(f"{inputs.row_context}: {e}")
                continue

            self.table_columns[inputs.table_name].append(column_obj)
            if inputs.has_enumerations:
                self.enum_flags.add(
                    (
                        _normalise(inputs.table_name),
                        _normalise(inputs.column_name),
                    )
                )

        if errors:
            raise DataDictionaryImportError(
                "Errors while parsing Columns sheet:\n" + list_as_bullets(errors)
            ) from None

    # Validate Enumeration Flags
    def _validate_enum_flags(self) -> None:
        missing: list[str] = []
        for key in self.enum_flags:
            if key not in self.enumerations or not self.enumerations[key]:
                table_name, column_name = key
                missing.append(
                    f"{table_name}.{column_name} marked as having enumerations but none defined in Enumerations sheet."
                )
        if missing:
            # Template issue, not model construction → ImportError
            raise DataDictionaryImportError(
                "Missing enumerations:\n" + list_as_bullets(missing)
            )

    # Build Tables
    def _build_tables(self) -> None:
        self.tables = []
        for table_name, table_description in self.table_metadata.items():
            columns_for_table = self.table_columns.get(table_name, [])
            if not columns_for_table:
                raise DataDictionaryImportError(
                    f"Table '{table_name}' has no columns defined in Columns sheet."
                )
            try:
                self.tables.append(
                    Table(
                        name=table_name,
                        description=table_description,
                        columns=columns_for_table,
                    )
                )
            except DataDictionaryError as e:
                # model-level errors (e.g., duplicate orders inside Table) bubble as DataDictionaryError
                raise DataDictionaryImportError(f"In table {table_name!r}: {e}") from e

    # Validate Foreign Keys
    def _validate_foreign_keys(self) -> None:
        name_to_table = {_normalise(t.name): t for t in self.tables}
        errors: list[str] = []
        for table in self.tables:
            for column in table:
                if not column.foreign_key:
                    continue
                for target in column.foreign_key:
                    if target.count(".") != 1:
                        errors.append(
                            f"{table.name}.{column.name} foreign key must be 'TABLE.COLUMN' (got {target!r})."
                        )
                        continue
                    target_table_raw, target_column_raw = target.split(".", 1)
                    target_table_name = _strip(target_table_raw)
                    target_column_name = _strip(target_column_raw)
                    referenced_table = name_to_table.get(_normalise(target_table_name))
                    if not referenced_table:
                        errors.append(
                            f"{table.name}.{column.name} references unknown table {target_table_name!r}."
                        )
                        continue
                    try:
                        referenced_table.get_column(target_column_name)
                    except KeyError:
                        errors.append(
                            f"{table.name}.{column.name} references unknown column {target_table_name}.{target_column_name}."
                        )
        if errors:
            # Template issue → ImportError
            raise DataDictionaryImportError(
                "Foreign key validation errors:\n" + list_as_bullets(errors)
            )

    # Parse Columns Helpers
    def _prepare_columns_sheet(self) -> tuple[pd.DataFrame, dict[str, str]]:
        columns_df = self._read_sheet("columns", dtype=str, keep_default_na=False)
        header_map = _norm_header_map(columns_df.columns)
        # ensure required headers exist
        for key in ("table", "column", "order", "data_type"):
            _get_required_header(header_map, key)
        return columns_df, header_map

    def _columns_headers(
        self, header_map: dict[str, str]
    ) -> tuple[
        str,
        str,
        str,
        str,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
        str | None,
    ]:
        table_col_header = _get_required_header(header_map, "table")
        column_col_header = _get_required_header(header_map, "column")
        order_col_header = _get_required_header(header_map, "order")
        data_type_col_header = _get_required_header(header_map, "data_type")

        length_col_header = header_map.get("length")
        vocabulary_col_header = header_map.get("vocabularies")
        enumeration_flag_col_header = header_map.get("enumerations")
        primary_key_col_header = header_map.get("primary_key")
        foreign_key_col_header = header_map.get("foreign_key_target")
        description_col_header = header_map.get("column_description")
        required_col_header = header_map.get("required")
        return (
            table_col_header,
            column_col_header,
            order_col_header,
            data_type_col_header,
            length_col_header,
            vocabulary_col_header,
            enumeration_flag_col_header,
            primary_key_col_header,
            foreign_key_col_header,
            description_col_header,
            required_col_header,
        )

    def _extract_column_inputs(
        self,
        *,
        idx: int,
        row: pd.Series,
        table_col_header: str,
        column_col_header: str,
        order_col_header: str,
        data_type_col_header: str,
        length_col_header: str | None,
        vocabulary_col_header: str | None,
        enumeration_flag_col_header: str | None,
        primary_key_col_header: str | None,
        foreign_key_col_header: str | None,
        description_col_header: str | None,
        required_col_header: str | None,
    ) -> _ColumnInputs:
        row_context = f"(Columns row {idx + 2})"

        # Required presence
        missing_fields: list[str] = []
        if _is_missing(row[table_col_header]):
            missing_fields.append("Table")
        if _is_missing(row[column_col_header]):
            missing_fields.append("Column")
        if _is_missing(row[data_type_col_header]):
            missing_fields.append("Data Type")
        if _is_missing(row[order_col_header]):
            missing_fields.append("Order")
        if missing_fields:
            raise DataDictionaryImportError(
                f"{row_context}: missing required field(s): {', '.join(missing_fields)}."
            )

        table_name_raw = _strip(str(row[table_col_header]))
        column_name = _strip(str(row[column_col_header]))

        resolved_table_name = self._resolve_table_name(table_name_raw)
        if resolved_table_name is None:
            raise DataDictionaryImportError(
                f"{row_context}: Table '{table_name_raw}' not present in Tables sheet."
            )

        table_name = resolved_table_name

        order_int = _parse_int(row[order_col_header], "Order", row_context)
        length_int = (
            _parse_int(row[length_col_header], "Length", row_context, required=False)
            if length_col_header
            else None
        )
        primary_key_int = (
            _parse_int(
                row[primary_key_col_header], "Primary Key", row_context, required=False
            )
            if primary_key_col_header
            else None
        )

        try:
            vocabulary = (
                parse_delimited_list(str(row[vocabulary_col_header]))
                if (
                    vocabulary_col_header
                    and not _is_missing(row[vocabulary_col_header])
                )
                else None
            )
            foreign_key_target = (
                parse_delimited_list(str(row[foreign_key_col_header]))
                if (
                    foreign_key_col_header
                    and not _is_missing(row[foreign_key_col_header])
                )
                else None
            )
        except ValueError as error:
            raise DataDictionaryImportError(f"{row_context}: {error}") from error
        description = (
            str(row[description_col_header]).strip()
            if (description_col_header and not _is_missing(row[description_col_header]))
            else None
        )
        required = _parse_required_flag(row, required_col_header, row_context)

        try:
            data_type = DataType.parse(str(row[data_type_col_header]))
        except Exception as e:
            raise DataDictionaryImportError(
                f"{row_context}: invalid Data Type {row[data_type_col_header]!r}: {e}"
            ) from e

        has_enumerations = (
            _parse_truthy(row[enumeration_flag_col_header])
            if (
                enumeration_flag_col_header
                and not _is_missing(row[enumeration_flag_col_header])
            )
            else False
        )

        return _ColumnInputs(
            table_name=table_name,
            column_name=column_name,
            order_int=order_int,
            data_type=data_type,
            length_int=length_int,
            vocabulary=vocabulary,
            primary_key_int=primary_key_int,
            foreign_key_target=foreign_key_target,
            description=description,
            has_enumerations=has_enumerations,
            required=required,
            row_context=row_context,
        )

    def _make_column(self, inputs: _ColumnInputs) -> Column:
        enums_for_column = self.enumerations.get(
            (_normalise(inputs.table_name), _normalise(inputs.column_name)), {}
        )
        return Column(
            name=inputs.column_name,
            order=inputs.order_int,
            data_type=inputs.data_type,
            length=inputs.length_int,
            vocabulary=inputs.vocabulary,
            primary_key=inputs.primary_key_int,
            foreign_key=inputs.foreign_key_target,
            description=inputs.description,
            enumerations=enums_for_column,
            required=inputs.required,
        )


# Public Entry
def import_dictionary(filepath: str | Path) -> Dictionary:
    """
    Summary:
    Import a YAML or Excel data dictionary into a Python Dictionary object.

    Args:
        filepath (str | Path): Path to a YAML or Excel data dictionary file.

    Returns:
        Dictionary: A Python Dictionary object created from the Excel data dictionary.

    Raises:
        DataDictionaryImportError: If there is an error importing the data dictionary.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return _import_yaml_dictionary(path)
    if suffix in {".xlsx", ".xltx"}:
        return ExcelDataDictionary(path).to_dictionary()
    raise DataDictionaryImportError(
        f"Unsupported dictionary extension: {path.suffix}; "
        "supported extensions are .xlsx, .xltx, .yaml, and .yml."
    )


def _import_yaml_dictionary(filepath: Path) -> Dictionary:
    if not filepath.exists():
        raise DataDictionaryImportError(f"File not found: {filepath}")

    try:
        with filepath.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as error:
        raise DataDictionaryImportError(
            f"Unable to read YAML data dictionary {filepath}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise DataDictionaryImportError(
            "Invalid YAML data dictionary: the document must contain a mapping."
        )

    try:
        tables = []
        for table_data in data.get("tables", []):
            if not isinstance(table_data, dict):
                raise TypeError("Each table must be a mapping.")
            columns = []
            for column_data in table_data.get("columns", []):
                if not isinstance(column_data, dict):
                    raise TypeError("Each column must be a mapping.")
                columns.append(
                    Column(
                        name=column_data["name"],
                        order=column_data["order"],
                        data_type=column_data["data_type"],
                        length=column_data.get("length"),
                        vocabulary=column_data.get("vocabulary"),
                        primary_key=column_data.get("primary_key"),
                        foreign_key=column_data.get("foreign_key"),
                        enumerations=column_data.get("enumerations"),
                        description=column_data.get("description"),
                        required=column_data.get("required", False),
                    )
                )
            tables.append(
                Table(
                    name=table_data["name"],
                    description=table_data.get("description"),
                    columns=columns,
                )
            )
        return Dictionary(
            name=data.get("name"),
            tables=tables,
            organisations=data.get("organisations"),
            version=data.get("version"),
            version_notes=data.get("version_notes"),
            inclusion_criteria=data.get("inclusion_criteria"),
            exclusion_criteria=data.get("exclusion_criteria"),
            imported=True,
        )
    except (DataDictionaryError, KeyError, TypeError, ValueError) as error:
        raise DataDictionaryImportError(
            f"Invalid YAML data dictionary {filepath}: {error}"
        ) from error
