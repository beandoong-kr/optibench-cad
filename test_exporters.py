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
        self.assertIn("OptiBench CAD v1.5", dxf)
        self.assertTrue(dxf.strip().endswith("EOF"))

    def test_bom_csv_export_columns(self) -> None:
        csv_txt = exporters.export_bom_csv(self.traces[0], self.all_presets[0])
        reader = list(csv.reader(io.StringIO(csv_txt.lstrip("\ufeff"))))
        self.assertGreaterEqual(len(reader), len(self.all_presets[0]["elements"]) + 1)
        header = [c.lower() for c in reader[0]]
        self.assertTrue(any("label" in c or "element" in c for c in header))
        self.assertTrue(any("x" in c for c in header))
        self.assertTrue(any("irradiance" in c for c in header))

    def test_bom_csv_formula_injection_neutralized(self) -> None:
        fake_trace = {
            "bom": [
                {
                    "id": "=evil_id",
                    "label": "=CMD|' /C calc'!A0",
                    "type": "lens",
                    "x_mm": 100.0,
                    "y_mm": 200.0,
                    "hole_idx": "C04-R08",
                    "angle_deg": -45.0,
                    "diameter_mm": 25.4,
                    "ca_mm": 22.0,
                    "focal_length_mm": -100.0,
                    "beam_dia_mm": 5.0,
                    "fluence_j_cm2": 0.01,
                    "lidt_pct": 1.0,
                    "status": "OK",
                    "part_hint": "+SUM(A1:A5)",
                }
            ]
        }
        csv_txt = exporters.export_bom_csv(fake_trace)
        rows = list(csv.reader(io.StringIO(csv_txt.lstrip("\ufeff"))))
        data_row = rows[1]
        self.assertTrue(data_row[0].startswith("'="))
        self.assertTrue(data_row[1].startswith("'="))
        self.assertTrue(data_row[-1].startswith("'+"))
        # Signed numeric columns remain valid numbers
        self.assertEqual(data_row[6], "-45.00")
        self.assertEqual(data_row[9], "-100.0")


if __name__ == "__main__":
    unittest.main()
