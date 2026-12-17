# Contributing to OptiBench CAD

Contributions are welcome! Whether you are fixing an optics edge case, adding new standard optical components (e.g., diffraction gratings, prisms, waveplates, polarizers), improving DXF/SVG rendering, or adding textbook presets, please follow these guidelines:

1. **Preserve Physical Invariants**
   - Reflective optics must enforce the exact vector law of reflection on the front surface and strictly block rear-side incidence (`status='BLOCKED'`, zero transmission).
   - Keep coordinate conventions consistent: `(0, 0)` mm at top-left, `+x` right, `+y` down, `angle_deg` clockwise from `+x`.
2. **Keep Dependencies Minimal**
   - Core runtime depends only on the Python standard library, `numpy`, and `matplotlib`. Frontend uses vanilla HTML5 Canvas / CSS / ES6 JavaScript.
3. **Verify Before Submitting a PR**
   ```bash
   python -m unittest discover -s . -p "test_*.py" -v
   ```
4. **License**
   - By contributing, you agree that your contributions will be licensed under the MIT License.
