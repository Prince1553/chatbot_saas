#!/usr/bin/env python
import os
import sys

# Works around a Windows-only crash ("OMP: Error #15 ... libiomp5md.dll already
# initialized") caused by chromadb's bundled onnxruntime clashing with numpy's
# OpenMP runtime. The process aborts silently with no Python traceback when
# this isn't set. Harmless on Linux/Mac.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "chatbot_saas.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Is it installed and available on your PYTHONPATH? "
            "Did you forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
