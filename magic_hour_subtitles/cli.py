"""Click CLI for Magic Hour Dynamic Subtitles.

Usage:
    python -m magic_hour_subtitles INPUT_VIDEO -o OUTPUT_VIDEO [OPTIONS]
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import click
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from . import __version__
from magic_hour_subtitles._3_creative.style.caption_style_presets import CaptionStylePresetName
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
from magic_hour_subtitles._1_understanding.content_profile import ContentFormat
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory, PodcastFormat
from magic_hour_subtitles._3_creative.typography.typography import FONTS_DIR

console = Console()

# Resolve the bundled font path (works both as package and PyInstaller bundle)
if getattr(sys, "frozen", False):
    _PACKAGE_DIR = Path(sys._MEIPASS) / "magic_hour_subtitles"
else:
    _PACKAGE_DIR = Path(__file__).resolve().parent
_DEFAULT_FONT = FONTS_DIR / "Inter" / "static" / "Inter_24pt-Medium.ttf"


class _ConsoleStreamHandler(logging.StreamHandler):
    """Write to whatever sys.stdout/sys.stderr is when the record is emitted.

    ``main`` can run several times in one process (tests, embedding); a stream
    captured at the first call would miss later redirections.
    """

    def __init__(self, stream_name: str) -> None:
        self._stream_name = stream_name
        super().__init__()

    @property
    def stream(self):
        return getattr(sys, self._stream_name)

    @stream.setter
    def stream(self, _value) -> None:
        pass


def _show_run_diagnostics() -> None:
    """Print the engine's run report: INFO to stdout, warnings to stderr."""
    package = logging.getLogger("magic_hour_subtitles")
    if any(isinstance(h, _ConsoleStreamHandler) for h in package.handlers):
        return
    original = list(package.handlers), package.level, package.propagate
    report = _ConsoleStreamHandler("stdout")
    report.addFilter(lambda record: record.levelno < logging.WARNING)
    warnings = _ConsoleStreamHandler("stderr")
    warnings.setLevel(logging.WARNING)
    for handler in (report, warnings):
        handler.setFormatter(logging.Formatter("%(message)s"))
        package.addHandler(handler)
    package.setLevel(logging.INFO)
    context = click.get_current_context(silent=True)
    if context is not None:
        # Restore the host's logging after an embedded CLI invocation.
        package.propagate = False

        def restore():
            for handler in (report, warnings):
                handler.close()
            package.handlers, package.level, package.propagate = original

        context.call_on_close(restore)


def _validate_hex_color(
    _ctx: click.Context,
    param: click.Parameter,
    value: str | None,
) -> str | None:
    if value is None:
        return None
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", value):
        raise click.BadParameter(
            "must be a six-digit hex color such as #FFFFFF",
            param=param,
        )
    return f"#{value.lstrip('#').upper()}"


def _default_font_path() -> str:
    if _DEFAULT_FONT.is_file():
        return str(_DEFAULT_FONT)
    matches = list(FONTS_DIR.glob("**/SpaceGrotesk-Bold.ttf"))
    if not matches:
        matches = list(FONTS_DIR.glob("**/Montserrat-Bold.ttf"))
    if matches:
        return str(matches[0])
    raise click.ClickException(
        f"Bundled font not found at {_DEFAULT_FONT}. "
        "Please provide --font /path/to/font.ttf"
    )


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.argument("input_video", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-o", "--output", "output_video",
    type=click.Path(dir_okay=False),
    default=None,
    help="Output video path. Defaults to <input>_subtitled.mp4.",
)
# -- Mode -----------------------------------------------------------
@click.option(
    "--mode", "mode",
    type=click.Choice(["karaoke", "word", "chunk"], case_sensitive=False),
    default=None,
    help="Subtitle display mode [default: karaoke].",
)
@click.option(
    "--words-per-line", type=click.IntRange(min=1), default=None,
    help="Fixed words per line (auto-calculated if omitted).",
)
@click.option(
    "--max-lines", type=click.IntRange(min=1), default=None,
    help="Max lines per page in karaoke mode [default: 3].",
)
@click.option(
    "--words-per-chunk", type=click.IntRange(min=1), default=None,
    help="Words per chunk in chunk mode [default: 3].",
)
# -- Style ----------------------------------------------------------
@click.option(
    "--font", "font_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to a .ttf font file [default: bundled Akzidenz Grotesk / Space Grotesk Bold].",
)
@click.option(
    "--font-size", type=click.IntRange(min=1), default=None,
    help="Font size in pixels [default: ~5% of video height].",
)
@click.option("--font-color", callback=_validate_hex_color, default=None, help="Text color as hex [default: #FFFFFF].")
@click.option("--highlight-color", callback=_validate_hex_color, default=None, help="Current-word highlight color [default: #FFD700].")
@click.option("--outline-color", callback=_validate_hex_color, default=None, help="Outline color [default: #000000].")
@click.option("--outline-width", type=click.IntRange(min=0), default=None, help="Outline thickness in px [default: 5].")
@click.option("--shadow-color", callback=_validate_hex_color, default=None, help="Shadow color [default: #000000].")
@click.option("--shadow-offset", type=click.IntRange(min=0), default=None, help="Shadow offset in px [default: 2].")
@click.option("--highlight-size", type=click.IntRange(min=1), default=None, help="Font size in px for highlighted word (bigger = pop effect).")
@click.option("--uppercase", is_flag=True, default=False, help="Render all text in UPPERCASE.")
# -- Position -------------------------------------------------------
@click.option(
    "--position",
    type=click.Choice(
        ["top", "upper", "center", "lower", "bottom", "bottom-center-safe"],
        case_sensitive=False,
    ),
    default=None,
    help="Vertical position [default: bottom-center-safe].",
)
@click.option("--margin-x", type=click.IntRange(min=0), default=None, help="Horizontal margin in px [default: 10% of width].")
@click.option("--margin-y", type=click.IntRange(min=0), default=None, help="Vertical margin in px (for top/bottom anchors).")
# -- Transcription --------------------------------------------------
@click.option("--language", default="auto", help="ISO language code, or auto to detect the spoken language [default: auto].")
@click.option("--whisper-prompt", default=None, help="Pronunciation guide for Whisper.")
@click.option(
    "--transcript", "transcript_path",
    type=click.Path(exists=True, dir_okay=False), default=None,
    help="Path to a text transcript to guide Whisper recognition.",
)
@click.option(
    "--timed-words", "timed_words_path",
    type=click.Path(exists=True, dir_okay=False), default=None,
    help="timed-words.v1 JSON of words already timed elsewhere; skips ASR, still aligns.",
)
# -- Output ---------------------------------------------------------
@click.option("--export-srt", is_flag=True, default=False, help="Also export an .srt file.")
@click.option("--no-highlight", is_flag=True, default=False, help="Disable current-word highlighting.")
@click.option("--dynamic-captions", is_flag=True, default=False, help="Enable semantic caption chunking and tone-aware styling.")
@click.option(
    "--smart-placement/--no-smart-placement",
    default=None,
    help="Explicitly enable or disable scene-aware caption placement.",
)
@click.option("--content-category", type=click.Choice([category.value for category in ContentCategory]),
              default=None, help="Manual content category policy; overrides automatic classification.")
@click.option(
    "--content-format",
    type=click.Choice([fmt.value for fmt in ContentFormat if fmt != ContentFormat.UNKNOWN]),
    default=None,
    help="Manual content format profile; overrides automatic classification.",
)
@click.option("--auto-classify-content", is_flag=True, default=False,
              help="Infer content genre from the existing transcript. Manual --content-category wins.")
@click.option("--content-classifier", "content_classifier_mode",
              type=click.Choice(["heuristic", "semantic", "hybrid"]),
              default="heuristic", show_default=True,
              help="Transcript classifier used by --auto-classify-content.")
@click.option(
    "--podcast-format",
    type=click.Choice([format_.value for format_ in PodcastFormat]),
    default=None,
    help="Override duration routing for podcast/talking-head videos.",
)
@click.option("--behind-subject", is_flag=True, default=False, help="Enable foreground-aware behind-subject compositing.")
@click.option("--caption-diagnostics", is_flag=True, default=False, help="Print caption tone, keywords, and timing.")
@click.option("--creative-style/--no-creative-style", default=True, help="Enable approved creative style intelligence.")
@click.option("--ai-creative/--no-ai-creative", default=True, show_default=True, help="Use local contextual caption planning; --ai-palette can use vision independently.")
@click.option("--ai-vision/--no-ai-vision", default=True, show_default=True, help="Analyze sampled video frames with the local vision model.")
@click.option("--ai-review", is_flag=True, help="Review sampled rendered captions with the vision model; one repair pass.")
@click.option("--ai-palette", is_flag=True, help="Choose a subject-aware accent from verified visual evidence without changing caption geometry.")
@click.option("--caption-accent-color", default=None, metavar="#RRGGBB", help="Explicit caption accent; takes priority over inferred palettes.")
@click.option("--ai-audio", is_flag=True, help="Include local acoustic prosody evidence in creative planning.")
@click.option("--creative-plan", type=click.Path(exists=True, dir_okay=False), default=None, help="Replay a saved creative plan without model calls.")
@click.option("--local-creative-model", default=None, metavar="MODEL", help="Local text model (Ollama model tag or Hugging Face ID; default: llama3.2).")
@click.option("--local-vision-model", default=None, metavar="MODEL", help="Local vision model (Ollama model tag or Hugging Face ID; default: moondream).")
@click.option(
    "--caption-style-preset",
    type=click.Choice(list(TEMPLATE_CATALOG)),
    default=None,
    help="Select a current manual caption template.",
)
@click.option("--override-font", default=None, metavar="FONT",
              help="Template override: font of ordinary words (an id such as inter, montserrat, anton; see docs/TEMPLATES.md).")
@click.option("--override-highlight-font", default=None, metavar="FONT",
              help="Template override: font of the template's highlighted words.")
@click.option("--override-text-color", default=None, metavar="#RRGGBB", help="Template override: colour of ordinary words.")
@click.option("--override-highlight-color", default=None, metavar="#RRGGBB",
              help="Template override: colour of highlighted words (Billboard: the card).")
@click.option("--override-border-color", default=None, metavar="#RRGGBB",
              help="Template override: an outline of this colour around every word.")
@click.option("--template-variant", default=None, metavar="NAME",
              help="One of the template's named looks (Swatch: magazine, chaotic, swatch-colours) [default: its first].")
@click.option(
    "--preset",
    type=click.Choice(["tiktok", "reels", "shorts"], case_sensitive=False),
    default=None,
    help="Apply a platform preset (overrides style defaults); reading-line templates "
         "also keep captions inside that platform's UI safe area.",
)
@click.option(
    "--subtitle-mode",
    type=click.Choice(["normal", "creative"], case_sensitive=False),
    default="creative",
    show_default=True,
    help=(
        "Subtitle rendering mode. "
        "'creative' (default): full creative engine with category styling and phrase prominence. "
        "'normal': fixed bottom-center-safe placement, body-only typography, "
        "no PRIMARY/KEYWORD role differentiation."
    ),
)
@click.version_option(__version__, prog_name="magic-hour-subtitles")
@click.option("--face-side-policy", type=click.Choice(["classic", "face-side"]), default=None,
              help="Templates with both face-side and reading-line placement (Sara): face-side "
                   "(default for automatic creative runs) places each block beside the speaker's face "
                   "without changing typography; classic keeps the template's reading line.")
@click.option("--placement-engine", type=click.Choice(["legacy", "spatiotemporal"]), default="legacy", show_default=True,
              help="Opt in to measured spatiotemporal placement; NORMAL keeps its existing route.")
@click.option("--placement-selector", type=click.Choice(["greedy", "temporal"]), default="temporal", show_default=True)
@click.option("--vision-cache-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Frame-analysis cache directory (or MAGIC_HOUR_VISION_CACHE_DIR).")
def main(
    input_video: str,
    output_video: str | None,
    mode: str | None,
    words_per_line: int | None,
    max_lines: int | None,
    words_per_chunk: int | None,
    font_path: str | None,
    font_size: int | None,
    font_color: str | None,
    highlight_color: str | None,
    outline_color: str | None,
    outline_width: int | None,
    shadow_color: str | None,
    shadow_offset: int | None,
    highlight_size: int | None,
    uppercase: bool,
    position: str | None,
    margin_x: int | None,
    margin_y: int | None,
    language: str,
    whisper_prompt: str | None,
    transcript_path: str | None,
    timed_words_path: str | None,
    export_srt: bool,
    no_highlight: bool,
    dynamic_captions: bool,
    smart_placement: bool | None,
    face_side_policy: str | None,
    content_category: str | None,
    content_format: str | None,
    auto_classify_content: bool,
    content_classifier_mode: str,
    podcast_format: str | None,
    behind_subject: bool,
    caption_diagnostics: bool,
    creative_style: bool,
    ai_creative: bool,
    ai_vision: bool,
    ai_review: bool,
    ai_palette: bool,
    caption_accent_color: str | None,
    ai_audio: bool,
    creative_plan: str | None,
    local_creative_model: str | None,
    local_vision_model: str | None,
    caption_style_preset: str | None,
    template_variant: str | None,
    override_font: str | None,
    override_highlight_font: str | None,
    override_text_color: str | None,
    override_highlight_color: str | None,
    override_border_color: str | None,
    preset: str | None,
    subtitle_mode: str,
    placement_engine: str,
    placement_selector: str,
    vision_cache_dir: Path | None,
) -> None:
    """Generate animated subtitles for a video.

    Transcribes INPUT_VIDEO locally, resolves caption styling and placement,
    then renders subtitles with the selected typography and animation options.
    """
    from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe, get_ffmpeg_version, get_video_info
    from magic_hour_subtitles._4_layout.layout import resolve_visual_config
    from magic_hour_subtitles.core.models import CaptionOverrides, LayoutConfig, PipelineConfig, StyleConfig, VisionConfig
    from .pipeline import run_pipeline
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_preset
    from magic_hour_subtitles.core.contracts import CaptionStyleMode
    from magic_hour_subtitles._3_creative.planning.creative_planning.provider import load_env_defaults

    load_env_defaults()
    _show_run_diagnostics()

    # -- Banner & FFmpeg check --------------------------------------
    console.print(
        f"\n[bold]Magic Hour Dynamic Subtitles[/bold] v{__version__}",
        style="bold",
    )
    try:
        exe = get_ffmpeg_exe()
        ver = get_ffmpeg_version()
        console.print(f"  FFmpeg: {ver}", style="dim")
    except RuntimeError as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        raise SystemExit(1)

    # -- Video info -------------------------------------------------
    input_path = Path(input_video)
    try:
        with _spinner("Reading video metadata"):
            video_info = get_video_info(input_path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(
        f"  Video:  {video_info.width}x{video_info.height} "
        f"@ {video_info.fps:.1f}fps, {video_info.duration:.1f}s",
        style="dim",
    )

    # -- Resolve defaults via preset --------------------------------
    defaults = {}
    if preset:
        defaults = resolve_preset(preset, video_info.width, video_info.height)
        console.print(f"  Preset: {preset}", style="dim")

    def _val(explicit, key, fallback):
        if explicit is not None:
            return explicit
        return defaults.get(key, fallback)

    selected_style = CaptionStyleMode.DYNAMIC
    resolved_font = font_path or _default_font_path()
    resolved_font_size = max(
        1,
        _val(font_size, "font_size", int(video_info.height * 0.05)),
    )
    if selected_style is CaptionStyleMode.DYNAMIC and font_size is None and not preset:
        resolved_font_size = 0  # Resolve typography responsively from video dimensions.

    style = StyleConfig(
        font_path=resolved_font,
        font_size=resolved_font_size,
        font_color=_val(font_color, "font_color", "#FFFFFF"),
        highlight_color=_val(highlight_color, "highlight_color", "#FFD700"),
        outline_color=_val(outline_color, "outline_color", "#000000"),
        outline_width=_val(outline_width, "outline_width", 5),
        shadow_color=_val(shadow_color, "shadow_color", "#000000"),
        shadow_offset=_val(shadow_offset, "shadow_offset", 2),
        uppercase=uppercase,
        highlight_size=highlight_size if highlight_size is not None else 0,
        caption_style_mode=selected_style,
    )

    if no_highlight:
        style.highlight_color = style.font_color

    resolved_margin_x = _val(
        margin_x, "margin_x", int(video_info.width * 0.10)
    )
    if resolved_margin_x * 2 >= video_info.width:
        raise click.ClickException(
            "--margin-x must leave a positive-width subtitle area."
        )
    resolved_margin_y = _val(
        margin_y, "margin_y", int(video_info.height * 0.05)
    )
    if resolved_margin_y >= video_info.height:
        raise click.ClickException("--margin-y must be less than the video height.")

    layout_cfg = LayoutConfig(
        mode=_val(mode, "mode", "karaoke"),
        words_per_line=words_per_line,
        max_lines=_val(max_lines, "max_lines", 3),
        words_per_chunk=_val(words_per_chunk, "words_per_chunk", 3),
        position=_val(position, "position", "bottom-center-safe"),
        margin_x=resolved_margin_x,
        margin_y=resolved_margin_y,
    )
    style, layout_cfg = resolve_visual_config(video_info, style, layout_cfg)
    if video_info.height > video_info.width:
        console.print(
            f"  Portrait polish: font={style.font_size}px, "
            f"max_lines={layout_cfg.max_lines}",
            style="dim",
        )

    # -- Output path ------------------------------------------------
    if not output_video:
        stem = input_path.stem
        output_path = input_path.with_name(f"{stem}_subtitled.mp4")
    else:
        output_path = Path(output_video)

    if input_path.resolve() == output_path.resolve():
        raise click.ClickException("Input and output video paths must be different.")
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise click.ClickException(
            f"Could not create output directory: {output_path.parent}"
        ) from exc
    output_video = str(output_path)

    console.print(f"  Output: {output_video}", style="dim")
    console.print()

    try:
        pipeline_config = PipelineConfig(
            input_video=input_path,
            output_video=output_path,
            style=style,
            layout=layout_cfg,
            vision=VisionConfig(cache_dir=vision_cache_dir),
            language=language,
            whisper_prompt=whisper_prompt,
            transcript_path=transcript_path,
            timed_words_path=timed_words_path,
            export_srt=export_srt,
            dynamic_captions=(
                dynamic_captions or selected_style is not CaptionStyleMode.CLASSIC
            ),
            smart_placement=bool(smart_placement),
            smart_placement_is_manual=smart_placement is not None,
            behind_subject=behind_subject,
            caption_diagnostics=caption_diagnostics,
            creative_style=creative_style,
            ai_creative=ai_creative,
            ai_palette=ai_palette,
            caption_accent_color=caption_accent_color,
            ai_vision=ai_vision,
            ai_review=ai_review,
            prosody_enabled=ai_audio,
            creative_plan=creative_plan,
            creative_local_model=local_creative_model,
            creative_local_vision_model=local_vision_model,
            content_category=content_category,
            content_format=content_format,
            layout_position_is_manual=position is not None,
            layout_max_lines_is_manual=max_lines is not None,
            auto_classify_content=auto_classify_content,
            content_classifier_mode=content_classifier_mode,
            podcast_format=podcast_format,
            caption_style_preset=caption_style_preset,
            template_variant=template_variant,
            caption_overrides=CaptionOverrides(
                font=override_font, highlight_font=override_highlight_font, text_color=override_text_color,
                highlight_color=override_highlight_color, border_color=override_border_color),
            face_side_policy=face_side_policy,
            platform=preset,
            subtitle_mode=subtitle_mode,
            placement_engine=placement_engine,
            placement_selector=placement_selector,
        )
    except ValueError as exc:
        # Invalid combinations, an unknown font or an override the template cannot honour.
        raise click.ClickException(str(exc)) from exc

    # -- Pipeline ---------------------------------------------------
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    )
    task_ids: dict[str, int] = {}


    def _progress_cb(phase: str, current: int, total: int) -> None:
        if phase not in task_ids:
            task_ids[phase] = progress.add_task(phase, total=total)
        progress.update(task_ids[phase], completed=current, total=total)

    with progress:
        try:
            run_pipeline(
                pipeline_config,
                video_info=video_info,
                progress_callback=_progress_cb,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    console.print(f"\n[bold green]Done![/bold green] {output_video}\n")

    if export_srt:
        srt_path = Path(output_video).with_suffix(".srt")
        console.print(f"  SRT exported: {srt_path}")


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _spinner(message: str):
    """Context manager that shows a rich spinner while work runs."""
    return console.status(f"  {message}...", spinner="dots")


if __name__ == "__main__":
    main()
