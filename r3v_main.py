"""Точка входа для проверок и экспериментов R3V (отдельно от main.py с бенчмарками VDF).

Каждый модуль в r3v/demos/ с функциями add_arguments(parser) и run(args) автоматически
становится командой. Запуск из корня репозитория:
    python r3v_main.py --help
    python r3v_main.py puzzle --n-bits 512 --difficulty 64
"""
import argparse
import importlib
import pkgutil

import r3v.demos as demos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="r3v_main.py", description="R3V: демо и эксперименты")
    sub = parser.add_subparsers(dest="command", required=True)
    for info in sorted(pkgutil.iter_modules(demos.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"r3v.demos.{info.name}")
        doc = (module.__doc__ or "").strip().splitlines()
        cmd = sub.add_parser(info.name, help=doc[0] if doc else None)
        module.add_arguments(cmd)
        cmd.set_defaults(run=module.run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.run(args)


if __name__ == "__main__":  # обязательно: generate_N запускает процессы (на Windows - spawn)
    main()
