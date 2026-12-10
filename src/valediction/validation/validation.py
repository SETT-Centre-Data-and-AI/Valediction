from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Iterator

import numpy as np
from pandas import DataFrame, Series
from pandas.api.types import is_datetime64_any_dtype

from valediction.data_types.data_type_helpers import (
    infer_datetime_format,
)
from valediction.data_types.data_types import DataType
from valediction.datasets.datasets_helpers import DataLike, DatasetItemLike
from valediction.dictionary.model import Table
from valediction.exceptions import DataDictionaryImportError, DataIntegrityError
from valediction.integrity import get_config
from valediction.io.csv_readers import (
    CsvReadConfig,
    FrameChunk,
    iter_csv_chunks,
)
from valediction.progress import Progress
from valediction.support import _get_runtime_string, _normalise, calculate_runtime
from valediction.validation.helpers import (
    _allowed_formats_for,
    _column_has_values,
    _date_order_masks,
    _primary_key_text_columns_over_length_limit,
    _set_nulls,
    create_pk_hashes,
    invalid_mask_date,
    invalid_mask_datetime,
    invalid_mask_float,
    invalid_mask_integer,
    invalid_mask_integer_out_of_range,
    invalid_mask_text_forbidden_characters,
    invalid_mask_text_too_long,
    mask_to_ranges,
    pk_contains_whitespace_mask,
)
from valediction.validation.issues import Issues, IssueType, Range

IMPORTING_DATA = "Importing data"
ONE_TIME_STEPS: int = 2  # missing/extra column checks on the first chunk
CHUNK_STEPS: int = 14  # tweak if adding/amending step tracking
PRIMARY_KEY_STEPS: int = 5


class Validator:
    """
    Summary:
    Validates a dataset against a dictionary.

    Arguments:
    dataset_item (DatasetItemLike): dataset item to validate
    table_dictionary (Table): table dictionary to validate against
    feedback (bool): whether to provide feedback on validation (default: True)
    chunk_size (int): size of chunks to validate (default: 10_000_000)

    Raises:
    DataDictionaryImportError: if the provided dictionary is invalid
    DataIntegrityError: if the validated dataset contains invalid values
    """

    def __init__(
        self,
        dataset_item: DatasetItemLike,
        table_dictionary: Table,
        feedback: bool = True,
        chunk_size: int | None = 10_000_000,
        fail_fast: bool = False,
        _padding: int = 0,
    ):
        # User Variables
        self.dataset_item = dataset_item
        self.data: DataLike = dataset_item.data
        self.table_dictionary: Table = table_dictionary
        self.chunk_size: int = chunk_size
        self.feedback: bool = feedback
        self.fail_fast: bool = fail_fast
        self._padding: int = _padding

        # Config
        self.table_name: str = None
        self.issues: Issues = None
        self.csv_cfg: CsvReadConfig = None

        # Validation Tracking
        self.tracker_seen_non_nulls: dict[str, bool] = {}
        self.tracker_pk_hashes: dict[int, int] = {}
        self.tracker_pk_reported_first: set[int] = set()
        self._dt_format_cache: dict[str, str | None] = {}
        self._dt_needs_infer: set[str] = set()
        self._date_orders: dict[str, str] = {}
        self._date_order_anchor_rows: dict[str, int] = {}
        self._date_order_issue_created: set[str] = set()

        #  Helpers
        self._column_names: set[str] = {
            _normalise(n) for n in self.table_dictionary.get_column_names()
        }
        self._enumerations: dict[str, set[str]] = {
            column.name: {str(value) for value in column.enumerations}
            for column in self.table_dictionary
            if column.enumerations
        }

        # Progress Tracking
        self.progress: Progress | None = None
        self.est_chunk_count: int = None
        self._runtimes: dict[str, timedelta] = None
        self.__count_single_steps: int = 0
        self.__count_chunk_steps: int = 0

        # Setup
        self.__check_dictionary()
        self.__calculate_number_of_steps()
        self.__init_issues()
        self.__init_csv_cfg()
        self.__reset_pk_trackers()
        self.__import_datetime_format_cache()

    # Properties
    @property
    def data_is_path(self) -> bool:
        return isinstance(self.data, (Path, str))

    @property
    def data_is_dataframe(self) -> bool:
        return isinstance(self.data, DataFrame)

    @property
    def runtimes(self) -> dict[str, str]:
        return {
            step: _get_runtime_string(time_delta)
            for step, time_delta in self._runtimes.items()
        }

    # Initialisation
    def __check_dictionary(self):
        if self.table_dictionary is None or not isinstance(
            self.table_dictionary, Table
        ):
            raise DataDictionaryImportError(
                "Data Dictionary not yet imported or generated. "
                + "Validation must first have a Data Dictionary. "
                + "Please first run DataSet.import_dictionary(), including `primary_keys`."
            )

        self.table_dictionary.check()
        self.table_name = self.table_dictionary.name

    def __init_issues(self):
        self.issues = Issues()

    def __init_csv_cfg(self):
        self.csv_cfg = CsvReadConfig()

    def __reset_pk_trackers(self):
        self.tracker_pk_hashes: dict[int, int] = {}
        self.tracker_pk_reported_first: set[int] = set()

    def __import_datetime_format_cache(self) -> None:
        self._dt_format_cache.clear()
        self._dt_needs_infer.clear()

        for column in self.table_dictionary:
            name = column.name
            datetime_format = column.datetime_format
            data_type = column.data_type

            if data_type in (DataType.DATE, DataType.TIMESTAMP):
                self._dt_format_cache[name] = datetime_format

                if not datetime_format:
                    self._dt_needs_infer.add(name)

    # Column Scanning
    def _resolve_df_col(self, df: DataFrame, name: str) -> str | None:
        """Return the actual df column label matching name case-insensitively."""
        target = _normalise(name)
        return next((c for c in df.columns if _normalise(str(c)) == target), None)

    def _resolve_df_cols(self, df: DataFrame, names: list[str]) -> list[str]:
        resolved: list[str] = []
        for n in names:
            c = self._resolve_df_col(df, n)
            if c is not None:
                resolved.append(c)
        return resolved

    # Validate
    def validate(self):
        """
        Summary:
            Validate the dataset against the data dictionary

        Raises:
            DataDictionaryImportError: if the data dictionary has not yet been imported or generated
            DataDictionaryError: if the data dictionary contains invalid data
            ValueError: if the dataset contains invalid data
        """
        self.__progress_init()
        first_chunk = True
        stopped_early = False

        for chunk in self.__iterate_data_chunks(
            self.data, self.chunk_size, self.csv_cfg
        ):
            stopped_early = self._validate_chunk(chunk, first_chunk)
            first_chunk = False
            if stopped_early:
                break

        # Final Checks
        if not stopped_early:
            self._check_for_fully_null_column()

        # Finish:
        self.__reset_pk_trackers()
        self.__finish_validation(stopped_early=stopped_early)
        if self.issues:
            if stopped_early:
                message = (
                    "Fail-fast validation stopped after the first check that found "
                    "issues; more issues may exist.\n"
                    f"{self.issues}"
                )
                raise DataIntegrityError(message)
            raise DataIntegrityError(self.issues)

    def _validate_chunk(self, chunk: FrameChunk, first_chunk: bool) -> bool:
        df = chunk.df
        start = chunk.start

        if first_chunk:
            self._check_for_missing_columns(df)
            if self.fail_fast and self.issues:
                return True
            self._check_for_extra_columns(df)
            if self.fail_fast and self.issues:
                return True

        df = self._set_nulls(df)
        required_null_found = self._check_for_column_nulls(df, start_row=start)
        if self.fail_fast and required_null_found:
            return True
        checks = [
            lambda: self._check_primary_key_whitespace(df, start_row=start),
            lambda: self._check_primary_key_text_lengths(df, start_row=start),
            lambda: self._check_primary_key_integrity(df, start_row=start),
            lambda: self._infer_datetime_formats(df),
            lambda: self._check_column_types(df, start_row=start),
            lambda: self._check_enumerations(df, start_row=start),
            lambda: self._check_text_lengths(df, start_row=start),
            lambda: self._check_text_forbidden_chars(df, start_row=start),
        ]

        for check in checks:
            check()
            if self.fail_fast and self.issues:
                return True
        return False

    # Global Helpers

    def __iterate_data_chunks(
        self,
        data: Path | str | DataFrame,
        chunk_size: int | None,
        csv_config: CsvReadConfig | None = None,
    ) -> Iterator[FrameChunk]:
        """Yield FrameChunk and keep a running estimate of total chunks for the progress
        bar."""
        csv_config = csv_config or CsvReadConfig()
        # In-memory DataFrame: single chunk
        if isinstance(data, DataFrame):
            self.__begin_step(step=IMPORTING_DATA)
            n = len(data)
            if n == 0:
                self.__complete_step()
                return

            # One chunk only
            self.__progress_retarget_total(est_chunk_count=1)

            self.__complete_step()
            yield FrameChunk(
                df=data,
                start=0,
                end=n - 1,
                total_size=None,
                file_pos=None,
                bytes_read=None,
                chunk_index=1,
                total_bytes_read=None,
                total_chunks_seen=None,
            )
            return

        # Path/str: chunking

        iterator = iter_csv_chunks(
            path=Path(data), chunk_size=chunk_size, cfg=csv_config
        )
        while True:
            self.__begin_step(step=IMPORTING_DATA)
            try:
                chunk = next(iterator)
            except StopIteration:
                break

            est_chunk_count = chunk.estimate_chunk_count()
            self.__progress_retarget_total(est_chunk_count=est_chunk_count)

            # Bookkeeping & yield
            self.__complete_step()
            yield chunk

    # Finder Helpers
    def _find_data_type(self, column_name: str) -> DataType:
        return self.table_dictionary.get_column(column_name).data_type

    def _find_datetime_format(self, column_name: str) -> str:
        return self.table_dictionary.get_column(column_name).datetime_format

    def _find_max_length(self, column_name: str) -> int | None:
        return self.table_dictionary.get_column(column_name).length

    # Validation: Start Helpers
    def _check_for_missing_columns(self, df: DataFrame):
        self.__begin_step(step="Checking for missing columns")

        dict_names = self.table_dictionary.get_column_names()
        dict_keys = {_normalise(name) for name in dict_names}

        df_keys = {_normalise(str(column)) for column in df.columns}

        missing_keys = dict_keys - df_keys
        if missing_keys:
            for name in dict_names:
                if _normalise(name) in missing_keys:
                    self._save_issues(IssueType.MISSING_COLUMN, name)

        self.__complete_step()

    def _check_for_extra_columns(self, df: DataFrame):
        self.__begin_step(step="Checking for extra columns")

        dict_keys = {
            _normalise(name) for name in self.table_dictionary.get_column_names()
        }
        df_cols = [str(column) for column in df.columns]
        df_keys = {_normalise(column) for column in df_cols}

        extra_keys = df_keys - dict_keys
        if extra_keys:
            for col in df_cols:
                if _normalise(col) in extra_keys:
                    self._save_issues(IssueType.EXTRA_COLUMN, col)

        self.__complete_step()

    # Validation: Chunk Helpers
    def _set_nulls(self, df: DataFrame) -> DataFrame:
        self.__begin_step(step="Setting nulls")
        df = _set_nulls(df)
        self.__complete_step()
        return df

    def _check_for_column_nulls(self, df: DataFrame, start_row: int) -> bool:
        self.__begin_step(step="Checking for column nulls")
        for column in df.columns:
            # Check if previously checked and found
            seen_or_found = self.tracker_seen_non_nulls.get(column, False)
            if not seen_or_found:
                self.tracker_seen_non_nulls[column] = _column_has_values(df[column])

        primary_keys = {
            _normalise(column.name)
            for column in self.table_dictionary
            if column.primary_key is not None
        }
        required_null_found = False
        for column in self.table_dictionary:
            if not column.required or _normalise(column.name) in primary_keys:
                continue

            dataframe_column = self._resolve_df_col(df, column.name)
            if dataframe_column is None:
                continue

            invalid = df[dataframe_column].isna()
            if invalid.any():
                required_null_found = True
                self._save_issues(
                    IssueType.REQUIRED_NULL,
                    dataframe_column,
                    invalid,
                    start_row,
                )
        self.__complete_step()
        return required_null_found

    def _check_primary_key_whitespace(self, df: DataFrame, start_row: int) -> None:
        pk_cols = self.table_dictionary.get_primary_keys()
        if not pk_cols:
            return

        # Check for whitespace (text cols only)
        self.__begin_step(step="Checking for primary key whitespace")
        pk_keys = {_normalise(p) for p in pk_cols}
        pk_cols_text = [
            column.name
            for column in self.table_dictionary
            if _normalise(column.name) in pk_keys and column.data_type is DataType.TEXT
        ]

        if pk_cols_text:
            pk_cols_text_df = self._resolve_df_cols(df, pk_cols_text)
            space_mask = pk_contains_whitespace_mask(df[pk_cols_text_df])
            if space_mask.any():
                self._save_issues(IssueType.PK_WHITESPACE, None, space_mask, start_row)
        self.__complete_step()

    def _check_primary_key_text_lengths(self, df: DataFrame, start_row: int) -> None:
        self.__begin_step(step="Checking primary key text lengths")
        pk_cols = self.table_dictionary.get_primary_keys()
        if not pk_cols:
            self.__complete_step()
            return

        config = get_config()
        limit = int(getattr(config, "pk_col_max_length", 0) or 0)
        if limit <= 0:
            self.__complete_step()
            return

        pk_text_cols = _primary_key_text_columns_over_length_limit(
            self.table_dictionary,
            pk_cols,
            limit,
        )

        if pk_text_cols:
            for dict_col in pk_text_cols:
                df_col = self._resolve_df_col(df, dict_col)
                if df_col is None:
                    continue
                invalid = invalid_mask_text_too_long(df[df_col], limit)
                if invalid.any():
                    self._save_issues(
                        IssueType.TEXT_TOO_LONG, dict_col, invalid, start_row
                    )

        self.__complete_step()

    def _check_primary_key_integrity(self, df, start_row: int) -> None:
        pk_cols = self.table_dictionary.get_primary_keys()
        if not pk_cols:
            return

        one_chunk_validation = (
            start_row == 0
            and not self.tracker_pk_hashes
            and (
                self.data_is_dataframe
                or self.chunk_size is None
                or (isinstance(self.chunk_size, int) and self.chunk_size <= 0)
            )
        )

        if one_chunk_validation:
            self._check_primary_key_integrity_no_chunks(
                df=df, start_row=start_row, pk_cols=pk_cols
            )
            return

        self._check_primary_key_integrity_chunks(
            df=df, start_row=start_row, pk_cols=pk_cols
        )

    def _check_primary_key_integrity_no_chunks(
        self, df: DataFrame, start_row: int, pk_cols: list[str]
    ) -> None:
        pk_cols_df = self._resolve_df_cols(df, pk_cols)
        pk_frame = df[pk_cols_df]

        # Keep progress label for consistency with chunked path
        self.__begin_step(step="Creating primary key hashes")
        self.__complete_step()

        self.__begin_step(step="Checking for primary key nulls")
        null = pk_frame.isna().any(axis=1)
        non_null = ~null
        if null.any():
            self._save_issues(IssueType.PK_NULL, None, null, start_row)
        self.__complete_step()

        self.__begin_step(step="Checking for primary key collision")
        in_chunk_collision = non_null.copy()
        if non_null.any():
            in_chunk_local = pk_frame.loc[non_null].duplicated(keep=False)
            in_chunk_collision.loc[non_null] = in_chunk_local
        if in_chunk_collision.any():
            self._save_issues(
                IssueType.PK_COLLISION, None, in_chunk_collision, start_row
            )
        self.__complete_step()

        # Keep progress label for consistency with chunked path
        self.__begin_step(step="Caching primary keys")
        self.__complete_step()

    def _check_primary_key_integrity_chunks(
        self, df: DataFrame, start_row: int, pk_cols: list[str]
    ) -> None:
        # Create primary key hashes
        self.__begin_step(step="Creating primary key hashes")
        pk_cols_df = self._resolve_df_cols(df, pk_cols)
        pk_hashes = create_pk_hashes(df[pk_cols_df])

        self.__complete_step()

        # Primary Key Nulls
        self.__begin_step(step="Checking for primary key nulls")
        null = pk_hashes.isna()
        non_null = ~null
        pk_hashes_non_null = pk_hashes[non_null]

        if null.any():
            self._save_issues(IssueType.PK_NULL, None, null, start_row)
        self.__complete_step()

        # 2) In-chunk collisions
        self.__begin_step(step="Checking for primary key collision")

        codes, uniques = pk_hashes_non_null.factorize(sort=False)
        counts = np.bincount(codes, minlength=len(uniques))
        in_chunk_local = counts[codes] > 1
        in_chunk_collision = non_null.copy()
        in_chunk_collision.loc[non_null] = in_chunk_local

        # 3) Cross-chunk collisions
        seen_before = set(self.tracker_pk_hashes)
        unique_in_seen = np.fromiter(
            (unique in seen_before for unique in uniques),
            dtype=bool,
            count=len(uniques),
        )
        seen_before_local = unique_in_seen[codes]
        cross_chunk_local = seen_before_local & ~in_chunk_local
        cross_chunk_collision = non_null.copy()
        cross_chunk_collision.loc[non_null] = cross_chunk_local

        # 4) Valid in-chunk PKs:
        first_in_chunk_local = ~pk_hashes_non_null.duplicated(keep="first")
        first_appearance_local = first_in_chunk_local & ~seen_before_local

        # 7) Emit in-chunk collisions Issues
        if in_chunk_collision.any():
            self._save_issues(
                IssueType.PK_COLLISION, None, in_chunk_collision, start_row
            )

        # 7) Emit cross-chunk collisions Issues
        if cross_chunk_collision.any():
            self._save_issues(
                IssueType.PK_COLLISION, None, cross_chunk_collision, start_row
            )

            # Add the original PK row as a collision
            for h in pk_hashes_non_null[cross_chunk_local].unique():
                if h not in self.tracker_pk_reported_first:
                    first_row = self.tracker_pk_hashes[int(h)]
                    self.issues.add(
                        IssueType.PK_COLLISION,
                        table=self.table_name,
                        column=None,
                        ranges=[Range(first_row, first_row)],  # add directly
                        parent=self.dataset_item,
                    )
                    self.tracker_pk_reported_first.add(int(h))
        self.__complete_step()

        # 7) Record valid PKs
        self.__begin_step(step="Caching primary keys")
        if first_appearance_local.any():
            pos = np.flatnonzero(first_appearance_local.to_numpy())
            vals = pk_hashes_non_null.to_numpy()[pos]
            start_rows = start_row + pos
            for h, r in zip(vals, start_rows, strict=False):
                self.tracker_pk_hashes.setdefault(int(h), int(r))
        self.__complete_step()

    def _infer_datetime_formats(self, df: DataFrame) -> None:
        self.__begin_step(step="Inferring datetime formats")
        if not self._dt_needs_infer:
            self.__complete_step()
            return

        cols = [
            (dict_col, df_col)
            for dict_col in self._dt_needs_infer
            if (df_col := self._resolve_df_col(df, dict_col)) is not None
        ]
        if not cols:
            self.__complete_step()
            return

        from valediction.validation.helpers import _allowed_formats_for

        for dict_col, df_col in cols:
            if is_datetime64_any_dtype(df[df_col].dtype):
                self._dt_needs_infer.discard(dict_col)
                continue

            unique = df[df_col].astype("string").str.strip().dropna().unique()
            if len(unique) == 0:
                continue

            try:
                fmt = infer_datetime_format(Series(unique, dtype="string"))
            except ValueError:
                continue

            if not fmt or fmt is False:
                continue

            col_dtype = self._find_data_type(dict_col)  # case-insensitive getter
            allowed_formats = _allowed_formats_for(col_dtype)
            if col_dtype == DataType.DATE:
                allowed_formats.extend(_allowed_formats_for(DataType.TIMESTAMP))
            if fmt not in allowed_formats:
                continue

            self._dt_format_cache[dict_col] = fmt
            self._dt_needs_infer.discard(dict_col)

        self.__complete_step()

    def _save_issues(
        self,
        issue_type: IssueType,
        column: str | None = None,
        invalid: Series | None = None,
        start_row: int | None = None,
    ) -> None:
        if invalid is not None and start_row is None:
            raise ValueError(
                "'start_row' must be provided when 'invalid' mask is provided"
            )

        ranges = None if invalid is None else mask_to_ranges(invalid, start_row)
        self.issues.add(
            issue_type=issue_type,
            table=self.table_name,
            column=column,
            ranges=ranges,
            parent=self.dataset_item,
        )

    def _check_column_types_integer(
        self, col: str, series: Series, start_row: int, allow_bigint: bool
    ) -> None:
        invalid = invalid_mask_integer(series)
        if invalid.any():
            self._save_issues(IssueType.TYPE_MISMATCH, col, invalid, start_row)

        # Check for out of range integers
        if allow_bigint is False:
            out_of_range = invalid_mask_integer_out_of_range(
                series, invalid_integer_mask=invalid
            )
            if out_of_range.any():
                self._save_issues(
                    IssueType.INTEGER_OUT_OF_RANGE, col, out_of_range, start_row
                )

    def _check_date_order(
        self,
        col: str,
        series: Series,
        invalid: Series,
        start_row: int,
        dtype: DataType,
    ) -> None:
        formats = [self._dt_format_cache.get(col) or self._find_datetime_format(col)]
        formats.extend(fmt for fmt in _allowed_formats_for(dtype) if fmt not in formats)
        if dtype == DataType.DATE:
            formats.extend(
                fmt
                for fmt in _allowed_formats_for(DataType.TIMESTAMP)
                if fmt not in formats
            )

        valid = series.notna() & ~invalid
        dayfirst, monthfirst = _date_order_masks(series, valid, formats)
        if not dayfirst.any() and not monthfirst.any():
            return

        key = _normalise(str(col))
        dayfirst_positions = np.flatnonzero(dayfirst)
        monthfirst_positions = np.flatnonzero(monthfirst)
        established = self._date_orders.get(key)

        if established is None:
            first_dayfirst = (
                dayfirst_positions[0] if dayfirst_positions.size else len(series)
            )
            first_monthfirst = (
                monthfirst_positions[0] if monthfirst_positions.size else len(series)
            )
            if first_dayfirst < first_monthfirst:
                established = "dayfirst"
                anchor_position = first_dayfirst
            else:
                established = "monthfirst"
                anchor_position = first_monthfirst
            self._date_orders[key] = established
            self._date_order_anchor_rows[key] = start_row + int(anchor_position)

        conflicting = monthfirst if established == "dayfirst" else dayfirst
        if not conflicting.any():
            return

        ranges = mask_to_ranges(Series(conflicting, index=series.index), start_row)
        if key not in self._date_order_issue_created:
            anchor = self._date_order_anchor_rows[key]
            ranges.append(Range(anchor, anchor))
            self._date_order_issue_created.add(key)
        self.issues.add(
            issue_type=IssueType.INCONSISTENT_DATE,
            table=self.table_name,
            column=col,
            ranges=ranges,
            parent=self.dataset_item,
        )

    def _check_column_types(self, df: DataFrame, start_row: int) -> None:
        self.__begin_step(step="Checking column types")
        present = [
            col for col in df.columns if _normalise(str(col)) in self._column_names
        ]
        config = get_config()
        for col in present:
            dtype = self._find_data_type(col)
            if dtype == DataType.TEXT:
                continue

            series = df[col]
            if dtype == DataType.INTEGER:
                self._check_column_types_integer(
                    col, series, start_row, config.allow_bigint
                )
                continue

            if dtype == DataType.FLOAT:
                invalid = invalid_mask_float(series)
            elif dtype == DataType.DATE:
                fmt = self._dt_format_cache.get(col) or self._find_datetime_format(col)
                invalid = invalid_mask_date(series, fmt)
                self._check_date_order(col, series, invalid, start_row, dtype)
            elif dtype == DataType.TIMESTAMP:
                fmt = self._dt_format_cache.get(col) or self._find_datetime_format(col)
                invalid = invalid_mask_datetime(series, fmt)
                self._check_date_order(col, series, invalid, start_row, dtype)
            else:
                continue

            if invalid.any():
                self._save_issues(IssueType.TYPE_MISMATCH, col, invalid, start_row)
        self.__complete_step()

    def _check_enumerations(self, df: DataFrame, start_row: int) -> None:
        self.__begin_step(step="Checking enumerations")
        for column_name, valid_values in self._enumerations.items():
            data_column = self._resolve_df_col(df, column_name)
            if data_column is None:
                continue

            values = df[data_column].astype("string")
            invalid = values.notna() & ~values.isin(valid_values)
            if invalid.any():
                self._save_issues(
                    IssueType.ENUMERATION_MISMATCH,
                    data_column,
                    invalid,
                    start_row,
                )
        self.__complete_step()

    def _check_text_lengths(self, df: DataFrame, start_row: int) -> None:
        self.__begin_step(step="Checking text lengths")
        present = [
            col for col in df.columns if _normalise(str(col)) in self._column_names
        ]
        for col in present:
            if self._find_data_type(col) != DataType.TEXT:
                continue
            max_len = self._find_max_length(col)
            invalid = invalid_mask_text_too_long(df[col], max_len)
            if invalid.any():
                self._save_issues(IssueType.TEXT_TOO_LONG, col, invalid, start_row)
        self.__complete_step()

    def _check_text_forbidden_chars(self, df: DataFrame, start_row: int) -> None:
        self.__begin_step(step="Checking for forbidden characters")
        present = [
            col for col in df.columns if _normalise(str(col)) in self._column_names
        ]
        for col in present:
            if self._find_data_type(col) != DataType.TEXT:
                continue
            mask = invalid_mask_text_forbidden_characters(df[col])
            if mask.any():
                self._save_issues(IssueType.FORBIDDEN_CHARACTER, col, mask, start_row)
        self.__complete_step()

    # Validation: Final Helpers
    def _check_for_fully_null_column(self):
        config = get_config()
        if config.enforce_no_null_columns:
            self.__begin_step(step="Checking for fully null columns")
            for column, seen in self.tracker_seen_non_nulls.items():
                if not seen:
                    self._save_issues(IssueType.FULLY_NULL_COLUMN, column)
            self.__complete_step()

    # Progress Helpers
    def __calculate_number_of_steps(self) -> None:
        config = get_config()
        self.__count_single_steps = ONE_TIME_STEPS + int(config.enforce_no_null_columns)
        self.__count_chunk_steps = CHUNK_STEPS - (
            0 if self.table_dictionary.get_primary_keys() else PRIMARY_KEY_STEPS
        )

    def __progress_init(self) -> None:
        if not self.feedback:
            self.progress = Progress(enabled=False)
            return

        total_steps = (
            self.__count_single_steps + self.__count_chunk_steps
            if (
                self.data_is_dataframe
                or self.chunk_size is None
                or self.chunk_size <= 0
            )
            else None
        )
        self.est_chunk_count = None
        pad = " " * self._padding if self._padding else ""

        self.progress = Progress(
            desc=f"Validating {self.table_name}: {pad}",
            starting_step=IMPORTING_DATA,
            est_total=total_steps,
            smoothing_steps=CHUNK_STEPS,
        )

    def __progress_retarget_total(self, est_chunk_count: int) -> None:
        """Once est_chunk_count is known, resize the bar without losing progress."""
        if est_chunk_count != self.est_chunk_count:
            self.est_chunk_count = est_chunk_count
            new_total = self.__count_single_steps + (
                self.__count_chunk_steps * self.est_chunk_count
            )
            self.progress.retarget_total(new_total=new_total)

    def __finish_validation(self, stopped_early: bool = False) -> None:
        completed = (
            "Failed fast with issues"
            if stopped_early and self.issues
            else "Completed with issues"
            if self.issues
            else "Completed"
        )
        step = (
            f"{completed} ({calculate_runtime(start=self.progress.full_start).message})"
        )
        save_as = "Total"
        good = False if self.issues else True
        self.progress.finish(
            postfix=step,
            save_as=save_as,
            good=good,
            complete=not (stopped_early and self.issues),
        )
        self._runtimes = self.progress.runtimes
        self.progress.close()

    def __begin_step(self, step: str | None = None) -> None:
        self.progress.begin_step(step=step)

    def __complete_step(self) -> None:
        self.progress.complete_step()
