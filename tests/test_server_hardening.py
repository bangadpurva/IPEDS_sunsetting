import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from app.ipeds_connect import server
from app.ipeds_connect.llm_coach import coach_with_optional_llm


class ServerHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.StudentPathwayHandler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        server.CHAT_REQUESTS.clear()

    def _get(self, path, headers=None):
        request = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()

    def test_health_has_security_headers(self):
        status, headers, body = self._get("/healthz")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertIn("Referrer-Policy", headers)

    @patch.dict(os.environ, {"ENABLE_ADMIN_ENDPOINTS": "0"})
    def test_pipeline_status_is_not_public(self):
        status, _, _ = self._get("/api/run-status")
        self.assertEqual(status, 403)

    @patch.dict(os.environ, {"ENABLE_ADMIN_ENDPOINTS": "1"}, clear=False)
    def test_tokenless_admin_refuses_proxied_requests(self):
        os.environ.pop("ADMIN_TOKEN", None)
        status, _, _ = self._get("/api/run-status", {"X-Forwarded-For": "203.0.113.9"})
        self.assertEqual(status, 403)
        status, _, _ = self._get("/api/run-status")
        self.assertEqual(status, 200)

    @patch.dict(os.environ, {"ENABLE_ADMIN_ENDPOINTS": "1", "ADMIN_TOKEN": "expected-token"})
    def test_admin_token_is_required_when_set(self):
        self.assertEqual(self._get("/api/run-status")[0], 403)
        self.assertEqual(self._get("/api/run-status", {"X-Admin-Token": "expected-token"})[0], 200)

    def test_directory_listing_is_disabled(self):
        status, _, body = self._get("/data/")
        self.assertEqual(status, 404)
        self.assertNotIn(b"programs.json", body)

    def test_agent_endpoint_is_rate_limited(self):
        for _ in range(server.CHAT_LIMIT_PER_MINUTE):
            server.CHAT_REQUESTS["127.0.0.1"].append(__import__("time").time())
        status, _, _ = self._get("/api/agent?prompt=nursing")
        self.assertEqual(status, 429)

    def test_session_ids_must_be_server_issued(self):
        self.assertIsNone(server.valid_session_id("../../etc"))
        self.assertIsNone(server.valid_session_id("guessable"))
        self.assertEqual(server.valid_session_id("a" * 32), "a" * 32)


class CoachFailureTests(unittest.TestCase):
    @patch.dict(os.environ, {"OPENAI_API_KEY": "placeholder", "OPENAI_BASE_URL": "http://127.0.0.1:9"}, clear=True)
    def test_model_failure_falls_back_without_leaking_details(self):
        programs = [{
            "cip2_name": "Computer & Information Sciences",
            "awlevel_name": "Bachelor's degree",
            "sunset_label": "Growth/Stable",
            "alignment": "In step",
            "program_net_pct_change": 5,
            "bls_growth_by_degree": 12,
            "bls_annual_openings_mapped": 1000,
            "job_designations": [],
        }]
        result = coach_with_optional_llm(programs, "I like software")
        self.assertEqual(result["mode"], "rules")
        self.assertIn("Best-fit paths", result["coach_answer"])
        self.assertNotIn("127.0.0.1", result["coach_answer"])
        self.assertNotIn("Reason", result["coach_answer"])


if __name__ == "__main__":
    unittest.main()
