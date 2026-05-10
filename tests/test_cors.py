from fastapi.testclient import TestClient

from app.main import create_app


def test_cors_allows_localhost_origin() -> None:
    app = create_app(init_database=False)

    with TestClient(app) as client:
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_allows_file_origin_null() -> None:
    app = create_app(init_database=False)

    with TestClient(app) as client:
        response = client.options(
            "/health",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "null"
