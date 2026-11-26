"""matplotlib の図を ffmpeg に渡して動画にする。

    from near_miss.common.media import FigureVideoWriter, encode_to_size
    with FigureVideoWriter(fig, "scene.mp4", fps=15) as w:
        for t in times:
            draw(t); w.add()
    encode_to_size("scene.mp4", "scene_1mb.mp4", target_bytes=950_000)

ffmpeg は外部のコマンド (依存関係には入れていない)。matplotlib はこの関数を呼ぶ側で読み込む。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def ffmpeg_path() -> str:
    p = shutil.which("ffmpeg")
    if p is None:
        raise RuntimeError("ffmpeg が見つかりません")
    return p


class FigureVideoWriter:
    """図の 1 コマずつを、RGBA のまま ffmpeg (libx264) に渡す。図の大きさは途中で変えない。"""

    def __init__(self, fig, path: str | Path, fps: float = 15, crf: int = 23, preset: str = "medium",
                 extra: list[str] | None = None):
        self.fig, self.path = fig, Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        self.size = (w - w % 2, h - h % 2)   # yuv420p は偶数の大きさが要る
        self.cmd = [ffmpeg_path(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps),
                    "-i", "-", "-vf", f"crop={self.size[0]}:{self.size[1]}:0:0", "-c:v", "libx264", "-preset", preset,
                    "-crf", str(crf), "-pix_fmt", "yuv420p", *(extra or []), str(self.path)]
        self.proc = None
        self.n = 0

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE)
        return self

    def add(self) -> None:
        self.fig.canvas.draw()
        self.proc.stdin.write(self.fig.canvas.buffer_rgba().tobytes())
        self.n += 1

    def __exit__(self, *exc) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0 and exc[0] is None:
            raise RuntimeError(f"ffmpeg が失敗しました: {' '.join(self.cmd)}")


def duration_s(path: str | Path) -> float:
    out = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def encode_to_size(src: str | Path, dst: str | Path, target_bytes: int, scale_width: int | None = None,
                   fps: float | None = None, preset: str = "veryslow", audio: bool = False) -> list[list[str]]:
    """容量の目標 (target_bytes) に合わせて、2 パスで書き出す。使ったコマンドを返す (記録用)。

    ビットレート = 目標の 95% / 長さ。画質を落とすか (scale_width)、コマの数を減らすか (fps) は呼ぶ側で決める。
    """
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    kbps = int(target_bytes * 8 * 0.95 / duration_s(src) / 1000)
    vf = [f"scale={scale_width}:-2"] if scale_width else []
    if fps:
        vf.append(f"fps={fps}")
    common = [ffmpeg_path(), "-v", "error", "-y", "-i", str(src)] + (["-vf", ",".join(vf)] if vf else []) + \
             ["-c:v", "libx264", "-preset", preset, "-b:v", f"{kbps}k", "-pix_fmt", "yuv420p"]
    with tempfile.TemporaryDirectory() as td:
        log = str(Path(td) / "pass")
        cmds = [common + ["-pass", "1", "-passlogfile", log, "-an", "-f", "mp4", "/dev/null"],
                common + ["-pass", "2", "-passlogfile", log] + ([] if audio else ["-an"]) + [str(dst)]]
        for c in cmds:
            subprocess.run(c, check=True)
    return cmds
