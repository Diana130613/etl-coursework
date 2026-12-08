"""Проверка доставки страницы и ее локальных ресурсов через FastAPI."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from app.main import create_app


class WebTests(unittest.TestCase):
    def test_static_page_and_assets_are_served_without_creating_database(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "target.db"
            with TestClient(create_app(storage_path=target)) as client:
                response = client.get("/")
                self.assertEqual(response.status_code, 200)
                self.assertIn('src="/static/app.js"', response.text)
                self.assertNotIn("preview-state", response.text)
                for name in ["app.js", "style.css"]:
                    self.assertEqual(client.get(f"/static/{name}")
                                     .status_code, 200)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
