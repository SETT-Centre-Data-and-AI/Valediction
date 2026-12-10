from pathlib import Path

import numpy as np
import pytest
from pandas import DataFrame

from valediction.convenience import validate
from valediction.data_types.data_types import DataType
from valediction.datasets.datasets import Dataset
from valediction.demo import DEMO_DATA, DEMO_DICTIONARY
from valediction.dictionary.model import Column, Dictionary, Table
from valediction.exceptions import DataDictionaryImportError, DataIntegrityError
from valediction.integrity import get_config, reset_default_config
from valediction.validation.issues import IssueType, Range
from valediction.validation.validation import Validator


# Parameters
@pytest.fixture(autouse=True)
def _isolate_global_default():  # noqa
    """Ensure each test starts from a clean global default and leaves it clean."""
    reset_default_config()
    yield
    reset_default_config()


@pytest.fixture(
    params=[None, 100, 1_000_000], ids=["no_chunk", "chunk_100", "chunk_1m"]
)
def chunk_size(request: pytest.FixtureRequest) -> int:
    return request.param


# Helpers
def create_dataset() -> Dataset:
    dataset = Dataset.create_from(DEMO_DATA)
    dataset.import_dictionary(DEMO_DICTIONARY)
    return dataset


def create_dataset_imported() -> Dataset:
    dataset = create_dataset()
    dataset.import_data()
    return dataset


def _expand_ranges(ranges: list[Range]) -> set[int]:
    rows: set[int] = set()
    for r in ranges:
        rows.update(range(r.start, r.end + 1))
    return rows


# Tests
def test_validation():
    # Check simple validation on Path
    dataset = create_dataset()
    dataset.validate()
    dataset.check()


def test_validation_feedback():
    # Check simple validation on Path
    dataset = create_dataset()
    dataset.validate(feedback=True)
    dataset.check()


@pytest.mark.parametrize(
    ("primary_key", "enforce_no_null_columns", "expected_steps"),
    [
        (True, False, 16),
        (True, True, 17),
        (False, False, 11),
        (False, True, 12),
    ],
)
def test_validation_progress_total_matches_applicable_steps(
    monkeypatch: pytest.MonkeyPatch,
    primary_key: bool,
    enforce_no_null_columns: bool,
    expected_steps: int,
) -> None:
    get_config().enforce_no_null_columns = enforce_no_null_columns
    dataset = Dataset.create_from({"TEST": DataFrame({"ID": ["1", "2"]})})
    column = Column(
        name="ID",
        order=1,
        data_type=DataType.TEXT,
        length=1,
        primary_key=1,
        required=not primary_key,
    )
    table = Table(name="TEST", columns=[column])
    if not primary_key:
        column.primary_key = None
        monkeypatch.setattr(Table, "check", lambda self, instantiation=False: None)

    dictionary = Dictionary(tables=[table])
    dataset.import_dictionary(dictionary)

    item = dataset[0]
    validator = Validator(
        dataset_item=item,
        table_dictionary=item.table_dictionary,
        feedback=True,
    )
    assert validator._Validator__count_single_steps == 2 + int(enforce_no_null_columns)
    assert validator._Validator__count_chunk_steps == (14 if primary_key else 9)

    validator.validate()

    progress = validator.progress
    assert progress.total_steps == expected_steps
    assert progress.completed_steps == expected_steps


def test_validation_import(chunk_size):
    # Check simple validation on DataFrame
    dataset = create_dataset_imported()
    dataset.import_data()
    dataset.validate(chunk_size=chunk_size)
    dataset.check()


def test_validation_raises_extra_column(chunk_size):
    dataset = create_dataset_imported()

    # Add a column, and check for errors
    dataset[0].data["TEST_EXTRA"] = "extra"

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.EXTRA_COLUMN
    ]
    assert issues


def test_validation_raises_missing_column(chunk_size):
    dataset = create_dataset_imported()

    # Drop the final column, and check for errors
    df = dataset[0].data
    dataset[0].data = dataset[0].data.drop(df.columns[-1], axis=1)

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.MISSING_COLUMN
    ]
    assert issues


def test_validation_raises_fully_null_column(chunk_size):
    config = get_config()
    config.enforce_no_null_columns = True
    dataset = create_dataset_imported()

    # Change the final column to nulls
    dataset[0].data[dataset[0].data.columns[-1]] = None

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.FULLY_NULL_COLUMN
    ]
    assert issues


def test_validation_raises_fully_null_column_with_default_null_mixture(chunk_size):
    config = get_config()
    config.enforce_no_null_columns = True

    null_values = config.null_values
    dataset = create_dataset_imported()

    # Change the final column to a mixture of nulls
    dataset[0].data[dataset[0].data.columns[-1]] = np.random.choice(
        null_values, size=len(dataset[0].data)
    )

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.FULLY_NULL_COLUMN
    ]
    assert issues


def test_validation_raises_pk_nulls(chunk_size):
    dataset = create_dataset_imported()
    df = dataset[0].data
    table_dictionary = dataset[0].table_dictionary
    pk_columns = table_dictionary.get_primary_keys()
    for column in table_dictionary:
        if column.name in pk_columns:
            column.required = True

    # Set the first row PKs to Null
    df.loc[0, pk_columns] = None

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.PK_NULL
    ]
    assert issues
    assert issues[0].ranges == [Range(0, 0)]
    assert not [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.REQUIRED_NULL
    ]


@pytest.mark.parametrize("as_csv", [False, True], ids=["dataframe", "csv"])
@pytest.mark.parametrize("chunk_size", [None, 2], ids=["single_chunk", "chunked"])
def test_required_column_nulls_report_row_ranges(as_csv, chunk_size, tmp_path):
    data = DataFrame(
        {
            "ID": ["1", "2", "3", "4", "5"],
            "REQUIRED_VALUE": ["ok", "", "ok", "null", "ok"],
            "OPTIONAL_VALUE": ["", "ok", "null", "ok", "none"],
        },
        dtype="string",
    )
    if as_csv:
        csv_path = tmp_path / "TABLE.csv"
        data.to_csv(csv_path, index=False)
        data = csv_path

    dataset = Dataset.create_from({"TABLE": data})
    dataset.import_dictionary(
        Dictionary(
            name="Required columns",
            tables=[
                Table(
                    name="TABLE",
                    columns=[
                        Column("ID", 1, "text", length=10, primary_key=1),
                        Column("REQUIRED_VALUE", 2, "text", length=10, required=True),
                        Column("OPTIONAL_VALUE", 3, "text", length=10),
                    ],
                )
            ],
        )
    )

    dataset.validate(feedback=False, chunk_size=chunk_size)
    with pytest.raises(DataIntegrityError):
        dataset.check()

    issues = [
        issue
        for issue in dataset["TABLE"].validator.issues
        if issue.type == IssueType.REQUIRED_NULL
    ]
    assert len(issues) == 1
    assert issues[0].column == "REQUIRED_VALUE"
    assert issues[0].ranges == [Range(1, 1), Range(3, 3)]


def test_validation_raises_pk_collision(chunk_size):
    dataset = create_dataset_imported()
    df = dataset[0].data
    table_dictionary = dataset[0].table_dictionary
    pk_columns = table_dictionary.get_primary_keys()

    # Copy the 1st row PKs to the 2nd, and the 5th to the 6th
    df.loc[1, pk_columns] = df.loc[0, pk_columns]
    df.loc[5, pk_columns] = df.loc[4, pk_columns]

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.PK_COLLISION
    ]
    assert issues
    assert issues[0].ranges == [Range(0, 1), Range(4, 5)]


def test_validation_raises_pk_collision_csv_no_chunk():
    dataset = create_dataset_imported()
    df = dataset[0].data.copy()
    table_dictionary = dataset[0].table_dictionary
    pk_columns = table_dictionary.get_primary_keys()

    # Copy the 1st row PKs to the 2nd, and the 5th to the 6th
    df.loc[1, pk_columns] = df.loc[0, pk_columns]
    df.loc[5, pk_columns] = df.loc[4, pk_columns]

    tmp_dir = Path("tests") / "_tmp"
    csv_path = tmp_dir / f"{table_dictionary.name}.csv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(csv_path, index=False)

        dataset_from_path = Dataset.create_from(csv_path)
        dataset_from_path.import_dictionary(DEMO_DICTIONARY)

        # Checks
        with pytest.raises(DataIntegrityError):
            dataset_from_path.validate(chunk_size=None)
            dataset_from_path.check()

        issues = [
            issue
            for issue in dataset_from_path[0].validator.issues
            if issue.type == IssueType.PK_COLLISION
        ]
        assert issues
        assert issues[0].ranges == [Range(0, 1), Range(4, 5)]
    finally:
        csv_path.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def test_validation_raises_pk_whitespace(chunk_size):
    dataset = create_dataset_imported()
    df = dataset[0].data
    table_dictionary = dataset[0].table_dictionary
    pk_columns = table_dictionary.get_primary_keys()

    # Get text PK Columns

    pk_cols_text = []
    for column in table_dictionary:
        if column.name in pk_columns and column.data_type in [DataType.TEXT]:
            pk_cols_text.append(column.name)

    if not pk_cols_text:
        raise Exception(
            f"No text PK columns in table '{table_dictionary.name}' to perform test"
        )

    # Inject whitespace into the PKs
    for row_index in (0, 1, 5):
        df.loc[row_index, pk_cols_text] = (
            df.loc[row_index, pk_cols_text].astype(str).str.slice(0, 3)
            + " "
            + df.loc[row_index, pk_cols_text].astype(str).str.slice(3)
        )

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[0].validator.issues
        if issue.type == IssueType.PK_WHITESPACE
    ]
    assert issues
    assert issues[0].ranges == [Range(0, 1), Range(5, 5)]


@pytest.mark.parametrize(
    "data_type", [DataType.DATE, DataType.TIMESTAMP, DataType.INTEGER, DataType.FLOAT]
)
def test_raises_mismatch_text_to_alternate(chunk_size, data_type: DataType):
    dataset = create_dataset_imported()

    # Set Tests
    TABLE = "LAB_TESTS"
    COLUMN = "SAMPLE_TYPE"
    DATA_TYPE = data_type

    # Change DataType
    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    column = table_dictionary.get_column(COLUMN)
    column.data_type = DATA_TYPE
    column.length = None

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.TYPE_MISMATCH
    ]
    assert issues


def test_raises_mismatch_float_to_integer(chunk_size):
    dataset = create_dataset_imported()

    # Set Tests
    TABLE = "LAB_TESTS"
    COLUMN = "RESULT_NUMERIC"
    DATA_TYPE = DataType.INTEGER

    # Change DataType
    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    column = table_dictionary.get_column(COLUMN)
    column.data_type = DATA_TYPE
    column.length = None

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.TYPE_MISMATCH
    ]
    assert issues


def test_raises_mismatch_datetime_to_date(chunk_size):
    dataset = create_dataset_imported()

    # Set Tests
    TABLE = "VITALS"
    COLUMN = "OBSERVATION_TIME"
    DATA_TYPE = DataType.DATE

    # Change DataType
    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    column = table_dictionary.get_column(COLUMN)
    column.data_type = DATA_TYPE
    column.length = None

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.TYPE_MISMATCH
    ]
    assert issues


def test_raises_mismatch_text_to_date(chunk_size):
    dataset = create_dataset_imported()

    # Set Tests
    TABLE = "DEMOGRAPHICS"
    COLUMN = "DATE_OF_BIRTH"

    # Insert String
    dataset[TABLE].data[COLUMN] = "not_a_date"

    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.TYPE_MISMATCH
    ]
    assert issues


def test_raises_text_too_long(chunk_size):
    dataset = create_dataset_imported()

    # Set Tests
    TABLE = "LAB_TESTS"
    COLUMN = "PATIENT_HASH"

    # Shorten Length
    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    column = table_dictionary.get_column(COLUMN)
    column.length = column.length - 3

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.TEXT_TOO_LONG
    ]
    assert issues


def test_raises_forbidden_characters(chunk_size):
    dataset = create_dataset_imported()
    config = get_config()
    config.forbidden_characters = ["^", "(", ")"]

    # Set Tests
    TABLE = "LAB_TESTS"
    COLUMN = "SAMPLE_TYPE"

    # Add Forbidden Characters
    df = dataset[TABLE].data
    df[COLUMN] = np.random.choice(config.forbidden_characters, size=len(df[COLUMN]))

    # Checks
    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.FORBIDDEN_CHARACTER
    ]
    assert issues


def test_passes_without_forbidden_characters(chunk_size):
    dataset = create_dataset_imported()
    config = get_config()
    config.forbidden_characters = ["^"]
    replacement = ["x"]

    # Set Tests
    TABLE = "LAB_TESTS"
    COLUMN = "SAMPLE_TYPE"

    # Add Forbidden Characters
    df = dataset[TABLE].data
    df[COLUMN] = np.random.choice(replacement, size=len(df[COLUMN]))

    # Checks
    dataset.validate(chunk_size=chunk_size)
    dataset.check()

    issues = [
        issue
        for issue in dataset[TABLE].validator.issues
        if issue.type == IssueType.FORBIDDEN_CHARACTER
    ]
    assert not issues


def test_raises_integer_out_of_range_no_overlap(chunk_size):
    dataset = create_dataset_imported()

    # Force strict INT4 behaviour
    config = get_config()
    config.allow_bigint = False

    # Pick a stable demo column and force it to INTEGER in the dictionary
    TABLE = "VITALS"
    COLUMN = "RESULT"

    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    col = table_dictionary.get_column(COLUMN)
    col.data_type = DataType.INTEGER
    col.length = None

    df = item.data
    n = len(df)
    df[COLUMN] = np.arange(n, dtype="int64").astype("object")

    # Inject known offenders (and one known good boundary)
    df.loc[0, COLUMN] = "2147483648"  # out of range (too big)
    df.loc[1, COLUMN] = "not_an_int"  # type mismatch
    df.loc[2, COLUMN] = "2147483647"  # ok (max int4)
    df.loc[3, COLUMN] = "-2147483649"  # out of range (too small)
    df.loc[4, COLUMN] = "3.14"  # type mismatch

    with pytest.raises(DataIntegrityError):
        dataset.validate(chunk_size=chunk_size)
        dataset.check()

    # Pull issues for this specific table/column
    type_mismatch_issues = [
        issue
        for issue in item.validator.issues
        if issue.type == IssueType.TYPE_MISMATCH
        and issue.table == TABLE
        and issue.column == COLUMN
    ]
    out_of_range_issues = [
        issue
        for issue in item.validator.issues
        if issue.type == IssueType.INTEGER_OUT_OF_RANGE
        and issue.table == TABLE
        and issue.column == COLUMN
    ]

    assert type_mismatch_issues, "Expected TYPE_MISMATCH issue for integer column"
    assert out_of_range_issues, "Expected INTEGER_OUT_OF_RANGE issue for integer column"

    # Exact ranges we injected (ensure stability + no accidental spread)
    assert type_mismatch_issues[0].ranges == [Range(1, 1), Range(4, 4)]
    assert out_of_range_issues[0].ranges == [Range(0, 0), Range(3, 3)]

    # Ensure they don't overlap at the row level
    tm_rows = _expand_ranges(type_mismatch_issues[0].ranges)
    oor_rows = _expand_ranges(out_of_range_issues[0].ranges)
    assert tm_rows.isdisjoint(oor_rows)


def test_passes_integer_out_of_range_when_allow_bigint_true(chunk_size):
    dataset = create_dataset_imported()

    # Ensure BIGINT is allowed
    config = get_config()
    config.allow_bigint = True

    TABLE = "VITALS"
    COLUMN = "RESULT"

    item = dataset[TABLE]
    table_dictionary = item.table_dictionary
    col = table_dictionary.get_column(COLUMN)
    col.data_type = DataType.INTEGER
    col.length = None

    df = item.data
    n = len(df)
    df[COLUMN] = np.arange(n, dtype="int64").astype("object")

    # BIGINTs
    df.loc[0, COLUMN] = "2147483648"
    df.loc[1, COLUMN] = "-2147483649"

    # Should not raise
    dataset.validate(chunk_size=chunk_size)
    dataset.check()

    # Expect no issues
    out_of_range_issues = [
        issue
        for issue in item.validator.issues
        if issue.type == IssueType.INTEGER_OUT_OF_RANGE
        and issue.table == TABLE
        and issue.column == COLUMN
    ]
    assert not out_of_range_issues


@pytest.mark.parametrize("as_csv", [False, True], ids=["dataframe", "csv"])
@pytest.mark.parametrize("chunk_size", [None, 2], ids=["single_chunk", "chunked"])
def test_validation_enforces_enumerations(as_csv, chunk_size, tmp_path):
    frame = DataFrame(
        {
            "ID": ["a", "b", "c", "d", "e", "f"],
            "CODE": ["1", "2", "INVALID", None, "BAD", "1"],
        }
    )
    if as_csv:
        csv_path = tmp_path / "TABLE.csv"
        frame.to_csv(csv_path, index=False)
        dataset = Dataset.create_from(csv_path)
    else:
        dataset = Dataset.create_from({"TABLE": frame})

    dictionary = Dictionary(
        tables=[
            Table(
                name="TABLE",
                columns=[
                    Column(
                        name="ID",
                        order=1,
                        data_type=DataType.TEXT,
                        length=1,
                        primary_key=1,
                    ),
                    Column(
                        name="CODE",
                        order=2,
                        data_type=DataType.TEXT,
                        length=7,
                        enumerations={1: "One", 2: "Two"},
                    ),
                ],
            )
        ]
    )
    dataset.import_dictionary(dictionary)

    dataset["TABLE"].validate(feedback=False, chunk_size=chunk_size)
    with pytest.raises(DataIntegrityError):
        dataset["TABLE"].check()

    issues = [
        issue
        for issue in dataset["TABLE"].validator.issues
        if issue.type == IssueType.ENUMERATION_MISMATCH
    ]
    assert len(issues) == 1
    assert issues[0].column == "CODE"
    assert issues[0].ranges == [Range(2, 2), Range(4, 4)]
    assert issues[0].inspect(print_header=False)["CODE"].tolist() == ["INVALID", "BAD"]


def test_validate_import(chunk_size):
    dataset = create_dataset()
    dataset.validate(chunk_size=chunk_size)
    dataset.import_data()  # will auto apply dictionary
    dataset.check()


def test_import_validate_apply(chunk_size):
    dataset = create_dataset()
    dataset.validate(chunk_size=chunk_size)
    dataset.apply_dictionary()


def test_raises_validate_without_dictionary():
    dataset = create_dataset()
    object.__setattr__(dataset[0], "table_dictionary", None)

    with pytest.raises(DataDictionaryImportError):
        dataset.validate()
        dataset.check()


def test_raises_apply_without_validation():
    dataset = create_dataset()

    with pytest.raises(DataIntegrityError):
        dataset.apply_dictionary()


def test_validate_convenience(chunk_size):
    dataset = validate(
        dataset=DEMO_DATA, dictionary=DEMO_DICTIONARY, chunk_size=chunk_size
    )
    dataset.check()


def test_validate_convenience_with_import(chunk_size):
    dataset = validate(
        dataset=DEMO_DATA,
        dictionary=DEMO_DICTIONARY,
        chunk_size=chunk_size,
        import_data=True,
    )
    dataset.check()


def test_validate_convenience_raises_error(chunk_size):
    config = get_config()
    config.forbidden_characters = ["a"]
    dataset = validate(
        dataset=DEMO_DATA,
        dictionary=DEMO_DICTIONARY,
        chunk_size=chunk_size,
        import_data=True,
    )
    with pytest.raises(DataIntegrityError):
        dataset.check()

    issues = [
        issue for issue in dataset.issues if issue.type == IssueType.FORBIDDEN_CHARACTER
    ]
    assert issues


if __name__ == "__main__":
    pytest.main([__file__])
