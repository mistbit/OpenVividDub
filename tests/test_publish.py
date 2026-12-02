"""Publishing packages from local videos and OpenVividDub pipeline outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from open_vivid_dub.atoms.publish import PublishPreflightError, prepare_publish_package
from open_vivid_dub.cli import app
from open_vivid_dub.media_tools import resolve_ffmpeg
from open_vivid_dub.schemas.publish import PublishManifest, PublishMetadata


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("publish-media")
    video = root / "sample.mp4"
    thumbnail = root / "cover.png"
    subprocess.run(
        [
            resolve_ffmpeg(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=320x180:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=48000",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            resolve_ffmpeg(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=640x360",
            "-frames:v",
            "1",
            str(thumbnail),
        ],
        check=True,
        capture_output=True,
    )
    return video, thumbnail


@pytest.fixture
def metadata() -> PublishMetadata:
    return PublishMetadata(
        title="How it works",
        description="English edition.",
        video_language="en",
        rights_confirmed=True,
        made_for_kids=False,
        contains_synthetic_media=False,
    )


@pytest.fixture
def subtitle(tmp_path: Path) -> Path:
    path = tmp_path / "source.srt"
    path.write_text("1\n00:00:00,100 --> 00:00:00,800\nHello!\n", encoding="utf-8")
    return path


def test_package_copies_media_and_portable_manifest(
    media: tuple[Path, Path], metadata: PublishMetadata, subtitle: Path, tmp_path: Path
) -> None:
    video, thumbnail = media
    out = tmp_path / "package"
    generated = prepare_publish_package(
        "youtube",
        video,
        out,
        metadata=metadata,
        subtitle_path=subtitle,
        subtitle_language="en-US",
        thumbnail_path=thumbnail,
    )
    manifest = PublishManifest.model_validate_json((out / "publish_manifest.json").read_bytes())
    assert manifest == generated
    assert not manifest.checks
    assert (out / manifest.video_path).read_bytes() == video.read_bytes()
    assert manifest.thumbnail_path == "thumbnail.png"
    assert (out / manifest.thumbnail_path).read_bytes() == thumbnail.read_bytes()
    assert manifest.subtitles[0].language == "en-US"
    assert (out / manifest.subtitles[0].path).read_bytes() == subtitle.read_bytes()
    assert (out / manifest.title_path).read_text(encoding="utf-8") == "How it works\n"
    assert (out / manifest.description_path).read_text(encoding="utf-8") == "English edition.\n"


def test_unconfirmed_decisions_are_reported_not_inferred(
    media: tuple[Path, Path], tmp_path: Path
) -> None:
    meta = PublishMetadata(title="A demo", video_language="zh-Hans")
    manifest = prepare_publish_package("youtube", media[0], tmp_path / "package", metadata=meta)
    assert {check.code for check in manifest.checks if check.severity == "review"} == {
        "rights.confirmation",
        "youtube.made_for_kids",
        "youtube.contains_synthetic_media",
    }
    assert manifest.metadata.made_for_kids is None
    assert not manifest.subtitles
    assert manifest.thumbnail_path is None


def test_errors_prevent_writing_a_package(
    media: tuple[Path, Path], subtitle: Path, tmp_path: Path
) -> None:
    invalid = PublishMetadata(title="x" * 101, video_language="en", rights_confirmed=False)
    subtitle.write_text("1\n00:00:00,000 --> 00:00:05,000\nToo long\n", encoding="utf-8")
    mislabeled_thumbnail = tmp_path / "cover.jpg"
    mislabeled_thumbnail.write_bytes(media[1].read_bytes())
    out = tmp_path / "package"
    with pytest.raises(PublishPreflightError) as caught:
        prepare_publish_package(
            "youtube",
            media[0],
            out,
            metadata=invalid,
            subtitle_path=subtitle,
            subtitle_language="en",
            thumbnail_path=mislabeled_thumbnail,
        )
    assert {check.code for check in caught.value.checks if check.severity == "error"} == {
        "youtube.title",
        "rights.confirmation",
        "subtitle.invalid",
        "youtube.thumbnail_format",
    }
    assert not out.exists()


@pytest.mark.parametrize("contents", [b"\xff", b"1\nno timestamp\nHello\n", b""])
def test_malformed_srt_blocks_package(
    contents: bytes,
    media: tuple[Path, Path],
    metadata: PublishMetadata,
    subtitle: Path,
    tmp_path: Path,
) -> None:
    subtitle.write_bytes(contents)
    with pytest.raises(PublishPreflightError, match="UTF-8|timestamps|no cues"):
        prepare_publish_package(
            "youtube",
            media[0],
            tmp_path / "package",
            metadata=metadata,
            subtitle_path=subtitle,
            subtitle_language="en",
        )


def test_existing_directory_is_not_overwritten(
    media: tuple[Path, Path], metadata: PublishMetadata, tmp_path: Path
) -> None:
    original = tmp_path / "video.mp4"
    original.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        prepare_publish_package("youtube", media[0], tmp_path, metadata=metadata)
    assert original.read_bytes() == b"existing"
    assert not (tmp_path / "publish_manifest.json").exists()


def test_unsupported_platform_and_missing_subtitle_language(
    media: tuple[Path, Path], metadata: PublishMetadata, subtitle: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Unsupported publishing platform"):
        prepare_publish_package("other", media[0], tmp_path, metadata=metadata)
    with pytest.raises(ValueError, match="language tag"):
        prepare_publish_package(
            "youtube", media[0], tmp_path, metadata=metadata, subtitle_path=subtitle
        )


def test_cli_reads_relative_pipeline_assets(
    media: tuple[Path, Path], metadata: PublishMetadata, subtitle: Path, tmp_path: Path
) -> None:
    source = tmp_path / "final_dubbed.mp4"
    source.write_bytes(media[0].read_bytes())
    pipeline = tmp_path / "pipeline_result.json"
    pipeline.write_text(
        json.dumps(
            {
                "solution": "dub",
                "source_uri": "master.mp4",
                "output_dir": ".",
                "final_video_path": source.name,
                "srt_path": subtitle.name,
                "total_elapsed_sec": 0,
            }
        ),
        encoding="utf-8",
    )
    meta = tmp_path / "metadata.json"
    meta.write_text(metadata.model_dump_json(), encoding="utf-8")
    out = tmp_path / "package"
    result = CliRunner().invoke(
        app,
        [
            "prepare-publish",
            "--platform",
            "youtube",
            "--pipeline-result",
            str(pipeline),
            "--subtitle-language",
            "en",
            "--metadata",
            str(meta),
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "publish_manifest.json").is_file()
    assert (out / "subtitles.srt").is_file()


def test_cli_reports_blocking_preflight_error(media: tuple[Path, Path], tmp_path: Path) -> None:
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"title": "<bad>", "video_language": "en"}), encoding="utf-8")
    out = tmp_path / "package"
    result = CliRunner().invoke(
        app,
        [
            "prepare-publish",
            "--platform",
            "youtube",
            "--video",
            str(media[0]),
            "--metadata",
            str(meta),
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 1
    assert "ERROR [youtube.title]" in result.output
    assert not out.exists()
