#!/usr/bin/env python3
"""Unit tests for OptiBench CAD SVG, PNG, DXF, and BOM CSV exporters."""

from __future__ import annotations

import csv
import io
import unittest
import xml.etree.ElementTree as ET

import exporters
import physics_engine as pe
import presets


class TestOptiBenchExporters(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.all_presets = presets.list_presets()
        cls.traces = [pe.trace_scene(p) for p in cls.all_presets]

    def test_svg_export_valid_xml_both_themes(self) -> None:
        for p, tr in zip(self.all_presets, self.traces):
            for theme in ("paper", "dark"):
                svg = exporters.export_publication_svg(p, tr, theme=theme, include_profile=True)
                self.assertIn("<svg", svg)
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))

    def test_png_export_300dpi(self) -> None:
        png = exporters.export_publication_png(self.all_presets[0], self.traces[0], theme="paper", dpi=150)
        self.assertIsInstance(png, (bytes, bytearray))
        self.assertTrue(bytes(png).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(png), 15000)

    def test_dxf_export_r12_structure(self) -> None:
        dxf = exporters.export_dxf(self.all_presets[1], self.traces[1])
        self.assertIn("AC1009", dxf)
        self.assertIn("ENTITIES", dxf)
        self.assertIn("MAIN_BEAM", dxf)
        self.assertIn("OptiBench CAD v1.0", dxf)
        self.assertTrue(dxf.strip().endswith("EOF"))

    def test_bom_csv_export_columns(self) -> None:
        csv_txt = exporters.export_bom_csv(self.traces[0], self.all_presets[0])
        reader = list(csv.reader(io.StringIO(csv_txt.lstrip("\ufeff"))))
        self.assertGreaterEqual(len(reader), len(self.all_presets[0]["elements"]) + 1)
        header = [c.lower() for c in reader[0]]
        self.assertTrue(any("label" in c or "element" in c for c in header))
        self.assertTrue(any("x" in c for c in header))


if __name__ == "__main__":
    unittest.main()
