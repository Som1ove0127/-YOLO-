from stove_guard import camera


def test_camera_helper_tries_fallback_backends(monkeypatch):
    calls = []

    class FakeCapture:
        def __init__(self, opened):
            self.opened = opened
            self.released = False

        def isOpened(self):
            return self.opened

        def release(self):
            self.released = True

    captures = [FakeCapture(False), FakeCapture(True)]

    def fake_video_capture(source, backend):
        calls.append((source, backend))
        return captures[len(calls) - 1]

    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_video_capture)

    opened = camera.open_video_capture(0)

    assert opened is captures[1]
    assert captures[0].released
    assert calls == [(0, camera.cv2.CAP_DSHOW), (0, camera.cv2.CAP_MSMF)]


def test_camera_helper_returns_none_when_all_backends_fail(monkeypatch):
    calls = []

    class ClosedCapture:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda source, backend: (calls.append(backend), ClosedCapture())[1])

    assert camera.open_video_capture(0) is None
    assert calls == [camera.cv2.CAP_DSHOW, camera.cv2.CAP_MSMF, camera.cv2.CAP_ANY]
