"""the model cannot output values wider than 12 tokens (GLiNER max_width), so database connection strings, session/API tokens, private keys and
genetic identifiers must be found by regex. The patterns follow public formats (RFC 3986 URIs, ADO.NET/ODBC connection strings, vendor token prefixes,
PEM/PGP armour, Bitcoin WIF, dbSNP rsIDs, HGVS), not the shapes our own generators invent. Hard negatives guard precision."""
import pytest

from config import AppConfig, Config
from pipeline.pattern_layer import PatternLayer


@pytest.fixture(scope="module")
def layer():
    PatternLayer._build_analyzer = lambda self: None
    return PatternLayer(AppConfig(settings=Config(model_profile="nvidia")))


def found(layer, entity_id, text):
    return [s.text for s in layer._run_custom_patterns(text) if s.entity_id == entity_id]


@pytest.mark.parametrize("text,value", [
    ("use postgres://app:pw@db.internal:5432/orders now", "postgres://app:pw@db.internal:5432/orders"),
    ("jdbc:oracle:thin:@db.corp:1521:ORCL is the url", "jdbc:oracle:thin:@db.corp:1521:ORCL"),
    ("jdbc:sqlserver://db.corp:1433;databaseName=hr;user=sa", "jdbc:sqlserver://db.corp:1433;databaseName=hr;user=sa"),
    ("conn: Server=tcp:db.corp,1433;Initial Catalog=billing;User Id=sa;", "Server=tcp:db.corp,1433;Initial Catalog=billing;User Id=sa;"),
    ("Data Source=mysql;Initial Catalog=billing", "Data Source=mysql;Initial Catalog=billing"),
    ("Driver={ODBC Driver 18 for SQL Server};Server=db;Database=hr;Uid=app;Pwd=x1;", "Driver={ODBC Driver 18 for SQL Server};Server=db;Database=hr;Uid=app;Pwd=x1;"),
    ("neo4j+s://graph.corp:7687 and more", "neo4j+s://graph.corp:7687"),
])
def test_database_connection_strings_are_found_in_full(layer, text, value):
    assert value in found(layer, "database_connection_string", text)


@pytest.mark.parametrize("text", [
    "The server=the one in the closet; restart it.",         # one key=value pair is not a connection string
    "Host=Alice; the meeting is at noon.",
    "see https://example.com/docs/postgres for the guide",
])
def test_database_connection_strings_ignore_prose(layer, text):
    assert found(layer, "database_connection_string", text) == []


@pytest.mark.parametrize("text,value", [
    ("token ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8", "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"),
    ("pat github_pat_" + "VjrC8Uv6spJzbnfqVgboKRopph0ogqPJagX9", "github_pat_" + "VjrC8Uv6spJzbnfqVgboKRopph0ogqPJagX9"),
    ("slack xoxp-78544060892-79868189284-b0SzSDAJTbhA7KTysDZ0rR3w", "xoxp-78544060892-79868189284-b0SzSDAJTbhA7KTysDZ0rR3w"),
    ("stripe " + "sk_live_" + "GTOBTsO2H7mrq4sPmE6eDpVj", "sk_live_" + "GTOBTsO2H7mrq4sPmE6eDpVj"),
    ("aws AKIA" + "LHRFUV3R3CO6WOTA here", "AKIA" + "LHRFUV3R3CO6WOTA"),
    ("Authorization: Bearer AMOlflN2qRlkx6XamZQITYDzEd8w", "AMOlflN2qRlkx6XamZQITYDzEd8w"),
    ("Set-Cookie: sessionid=a02d0d21da3354b26531f7eb72eafa74; Path=/; HttpOnly", "sessionid=a02d0d21da3354b26531f7eb72eafa74"),
    ("session id aca6c5e8-a467-25a0-580d-d16b792364f9 expired", "aca6c5e8-a467-25a0-580d-d16b792364f9"),
])
def test_session_and_api_tokens_by_public_format(layer, text, value):
    assert value in found(layer, "cookie_session_token", text)


@pytest.mark.parametrize("text", [
    "the token ring network was slow",
    "Bearer of bad news arrived today",
    "order 7f3b9c1e-aaaa-bbbb-cccc-123456789abc shipped",     # a UUID with no session or token word near it
    "AKIAIOSFODNN7 is too short to be a key id",
])
def test_session_and_api_tokens_ignore_prose(layer, text):
    assert found(layer, "cookie_session_token", text) == []


@pytest.mark.parametrize("text,value", [
    ("wif 5KGesfDkk7r63h1yxDXS33WpMcqBe7w1mMrkr9JC9nYxinbNp4v end", "5KGesfDkk7r63h1yxDXS33WpMcqBe7w1mMrkr9JC9nYxinbNp4v"),
    ("wif L3rpGZyPsBF3GmzHhuqCkTPsp1c8iWLdg51rP3sp7vm8tnEePoUa end", "L3rpGZyPsBF3GmzHhuqCkTPsp1c8iWLdg51rP3sp7vm8tnEePoUa"),
    ("private key: d176dbd70253532df96c42db8cdd8675538f3a9fa1d16cc5ebe1e19d43c63711", "d176dbd70253532df96c42db8cdd8675538f3a9fa1d16cc5ebe1e19d43c63711"),
    ("-----BEGIN PGP PRIVATE KEY BLOCK-----\n\nlQOYBF9Zk2oBCAC7q1fWm8Pd\nT3xYhV0aQeJr5NnLw2Ug\n-----END PGP PRIVATE KEY BLOCK-----", "-----BEGIN PGP PRIVATE KEY BLOCK-----\n\nlQOYBF9Zk2oBCAC7q1fWm8Pd\nT3xYhV0aQeJr5NnLw2Ug\n-----END PGP PRIVATE KEY BLOCK-----"),
])
def test_private_keys_by_public_format(layer, text, value):
    assert value in found(layer, "private_key", text)


@pytest.mark.parametrize("text", [
    "tx d176dbd70253532df96c42db8cdd8675538f3a9fa1d16cc5ebe1e19d43c63711 confirmed",      # a bare 64-hex hash is not a key without the word
    "Kilimanjaro is a mountain in Tanzania and Kenya is next door",
    "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----",                      # a certificate is public
])
def test_private_keys_ignore_look_alikes(layer, text):
    assert found(layer, "private_key", text) == []


@pytest.mark.parametrize("text,value", [
    ("variant rs1801133 found", "rs1801133"),
    ("HGVS NM_000059.3:c.5946delT reported", "NM_000059.3:c.5946delT"),
    ("accession NC_000013.11 region", "NC_000013.11"),
])
def test_genetic_identifiers_by_public_format(layer, text, value):
    assert value in found(layer, "biometric_dna", text)


@pytest.mark.parametrize("text", [
    "the rsync tool and rs485 serial bus",
    "route rs 12 is closed",
])
def test_genetic_identifiers_ignore_look_alikes(layer, text):
    assert found(layer, "biometric_dna", text) == []
