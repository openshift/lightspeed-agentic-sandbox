"""Fixtures for Sandbox unit tests that reuse core test sources."""

from tests.core_support import load_core_test_module

span_exporter = load_core_test_module("conftest").span_exporter
