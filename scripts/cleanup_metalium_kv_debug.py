#!/usr/bin/env python3
from pathlib import Path
import re

path = Path("/home/jake/src/llama-tt/ggml/src/ggml-metalium/ggml-metalium.cpp")
text = path.read_text()

text2 = re.sub(
    r"        static int s_skip = 0;\n        if\(s_skip < 16\) \{\n            fprintf\(stderr, \"set_tensor SKIP.*?s_skip\+\+;\n        \}\n        return;",
    "        return;",
    text,
    count=1,
    flags=re.S,
)

text2 = re.sub(
    r"\n    // VERIFY: read-back first written row.*?s_ver\+\+;\n        \}\n    \}\n\n    ggml_metalium_store_tensor\(dst_meta",
    "\n    ggml_metalium_store_tensor(dst_meta",
    text2,
    count=1,
    flags=re.S,
)

text2 = text2.replace("if(s_log < 400)", "if(s_log < 0)", 1)
text2 = text2.replace("if(s_pack < 6)", "if(s_pack < 0)", 1)
text2 = text2.replace("if(s_str < 6)", "if(s_str < 0)", 1)

path.write_text(text2)
print("cleaned", text != text2)
assert "ggml_is_contiguously_allocated(tensor)" in text2
assert "Always upload the ROOT" in text2
print("fixes present")
