"""02 — The bundled models, side by side.

Each model adds marks to the SAME base letters; they differ in which marks they
predict and how they were trained. There is no single "correct" diacritization
of bare text — several readings can be valid — so the models legitimately differ.

Run:  python examples/02_choose_a_model.py
"""

from text2tashkeel import EXTERNAL, Diacritizer, available_models

print("available models:", available_models())
print()

sentences = [
    "بسم الله الرحمن الرحيم",
    "العلم نور والجهل ظلام",   # "Knowledge is light, ignorance is darkness"
]

# Build each once.
models = {name: Diacritizer(name) for name in available_models() if name not in EXTERNAL}

for s in sentences:
    print("input:", s)
    for name, d in models.items():
        print(f"  {name:<12} {d.diacritize(s)}")
    print()

print(
    "Notes (scores in docs/08-models-and-benchmarks.md and docs/10-benchmark-report.md):\n"
    " - 'rawi-ensemble' is the default: the rawi-v2 network decides where a mark goes,\n"
    "   the rawi-v3 value head decides which, in one stitched ONNX graph.\n"
    " - 'rawi-v2-int8' is one rawi network, the smallest file (2.5 MB).\n"
    "Each score has a regression set and a training note; read them together."
)
