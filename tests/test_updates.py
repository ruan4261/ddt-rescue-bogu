import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from rescue_bogu.updates import REPO_URL, TAGS_URL, check_update


def response(data, more=False):
    stream = io.BytesIO(json.dumps(data).encode())
    stream.headers = {"Link": '<next>; rel="next"'} if more else {}
    return stream


@patch("rescue_bogu.updates.urlopen")
class UpdateTests(unittest.TestCase):
    def test_latest_stable_tag_across_pages(self, fetch):
        fetch.side_effect = [
            response([{"name": "v1.0.9"}, {"name": "v2.0.0-beta"}], more=True),
            response([{"name": "v1.0.10"}, {"name": "other"}]),
        ]
        status = check_update("1.0.9")
        self.assertIn("有更新可用", status.message)
        self.assertEqual(status.release_url, REPO_URL + "/releases/tag/v1.0.10")
        self.assertEqual(fetch.call_args.args[0].full_url, TAGS_URL + "&page=2")
        self.assertGreater(fetch.call_args.kwargs["timeout"], 0)

    def test_equal_ahead_missing_and_invalid(self, fetch):
        for data, message in [
            ([{"name": "1.0.9"}], "已为最新版本"),
            ([{"name": "v1.0.9"}], "已为最新版本"),
            ([{"name": "v1.0.8"}], "高于"),
            ([], "暂无"),
            ([{"name": "v2.0.0/../../"}], "暂无"),
            ({"message": "invalid"}, "无法访问最新版本"),
        ]:
            with self.subTest(data=data):
                fetch.return_value = response(data)
                status = check_update("1.0.9")
                self.assertIn(message, status.message)
                self.assertIsNone(status.release_url)

    def test_connection_errors_are_not_reported_as_up_to_date(self, fetch):
        for error in [
            URLError("offline"),
            URLError(TimeoutError()),
            TimeoutError(),
            HTTPError(TAGS_URL, 403, "forbidden", {}, None),
            HTTPError(TAGS_URL, 429, "limit", {}, None),
            HTTPError(TAGS_URL, 502, "error", {}, None),
        ]:
            with self.subTest(error=error):
                fetch.side_effect = error
                status = check_update()
                self.assertEqual(status.message, "无法访问最新版本")
                self.assertIsNone(status.release_url)
