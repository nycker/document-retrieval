from contextlib import ExitStack
from pathlib import Path
from unittest import TestCase

from fastapi.testclient import TestClient

from app import app


class DocumentRetrievalTests(TestCase):
    def setUp(self) -> None:
        context = ExitStack()
        self.addCleanup(context.close)
        self.client = context.enter_context(TestClient(app))

    def test_sample_download_matches_the_upload_fixture(self) -> None:
        response = self.client.get("/sample_library.txt")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-disposition"], 'attachment; filename="sample_library.txt"')
        self.assertEqual(response.content, Path(__file__).with_name("sample_library.txt").read_bytes())

    def test_sample_search_returns_source_excerpt(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        response = self.client.post("/api/ask", data={"question": "How do I reset my password?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("Forgot password", result["answer"])
        self.assertEqual(result["answer"], result["sources"][0]["text"])
        self.assertEqual(result["sources"][0]["filename"], "sample-help.txt")

    def test_search_ranks_passages_across_uploaded_files(self) -> None:
        excerpt = "The refund deadline is 30 calendar days after purchase."
        response = self.client.post(
            "/api/ask",
            data={"question": "What is the refund deadline?"},
            files=[
                ("files", ("shipping.txt", b"Orders ship within two business days.")),
                ("files", ("policy.TXT", f"Support is available daily.\n\n{excerpt}".encode("utf-8-sig"))),
            ],
        )
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["answer"], excerpt)
        self.assertEqual(result["passages_searched"], 3)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["filename"], "policy.TXT")
        self.assertEqual(result["sources"][0]["passage"], 2)

    def test_uploaded_files_replace_sample_and_allow_no_match(self) -> None:
        response = self.client.post(
            "/api/ask",
            data={"question": "How do I reset my password?"},
            files={"files": ("garden.txt", b"Roses bloom in June.")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": None, "sources": [], "passages_searched": 1})

    def test_rejects_unsupported_uploads(self) -> None:
        for filename, contents, expected in (
            ("policy.pdf", b"Some text", 415),
            ("invalid.txt", b"\xff", 422),
            ("empty.txt", b"  ", 422),
            ("large.txt", b"a" * (64 * 1024 + 1), 413),
        ):
            with self.subTest(filename=filename):
                response = self.client.post(
                    "/api/ask", data={"question": "refund"}, files={"files": (filename, contents)}
                )
                self.assertEqual(response.status_code, expected)
