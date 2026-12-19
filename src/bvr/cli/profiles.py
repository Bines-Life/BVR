"""CLI commands for registered voice-profile management."""

from __future__ import annotations

import argparse

from .common import _emit, _engine


def _cmd_profiles(args: argparse.Namespace) -> int:
    engine = _engine(args)
    if args.profiles_command == "list":
        profiles = engine.gallery.list_profiles()
        if args.json:
            _emit(profiles, json_mode=True)
        else:
            if not profiles:
                print("声纹库为空")
            for profile in profiles:
                threshold = (
                    "default"
                    if profile.threshold is None
                    else f"{profile.threshold:.3f}"
                )
                print(
                    f"{profile.profile_id:24s} {profile.display_name} "
                    f"samples={profile.sample_count} threshold={threshold} updated={profile.updated_at}"
                )
        return 0
    if args.profiles_command == "remove":
        engine.gallery.delete_profile(args.speaker)
        _emit({"removed": args.speaker}, json_mode=args.json)
        return 0
    if args.profiles_command == "rename":
        engine.gallery.rename_profile(args.speaker, args.name)
        _emit({"renamed": args.speaker, "display_name": args.name}, json_mode=args.json)
        return 0
    if args.profiles_command == "calibrate":
        if args.reset:
            engine.gallery.clear_calibrated_threshold()
            _emit({"gallery_threshold": None}, json_mode=args.json)
        else:
            result = engine.gallery.calibrate_threshold(
                minimum=engine.config.match_threshold,
                target_far=args.target_far,
                apply=args.apply,
            )
            _emit(result, json_mode=args.json)
        return 0
    if args.profiles_command == "threshold":
        value = None if args.value.lower() == "default" else args.value
        engine.gallery.set_threshold(
            args.speaker, float(value) if value is not None else None
        )
        _emit({"speaker": args.speaker, "threshold": value}, json_mode=args.json)
        return 0
    return 1
