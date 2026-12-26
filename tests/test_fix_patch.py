"""Tests for the flux-llama C source patch script.

fix_patch.py rewrites the lambda based cosine similarity in src/flux_llama.c
into a real function. The script must be safe to run more than once.
"""
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "fix_patch.py")

LAMBDA_SOURCE = """#include <stdio.h>

#define EMBEDDING_DIM 128

typedef struct {
    float vector[EMBEDDING_DIM];
} BytecodeEmbedding;

int main(void) {
    BytecodeEmbedding emb_cons, emb_creat, emb_pen;
    /* Cosine similarity between embeddings */
    auto float cosine_similarity = [](BytecodeEmbedding* a, BytecodeEmbedding* b) -> float {
    Cosine similarity between embeddings
    float dot = 0, mag_a = 0, mag_b = 0;
    for (int i = 0; i < EMBEDDING_DIM; i++) {
    dot += a->vector[i] * b->vector[i];
    mag_a += a->vector[i] * a->vector[i];
    mag_b += b->vector[i] * b->vector[i];
    }
    return dot / (sqrtf(mag_a) * sqrtf(mag_b) + 1e-8f);
    };
    printf("%f", cosine_similarity(&emb_cons, &emb_creat));
    printf("%f", cosine_similarity(&emb_cons, &emb_pen));
    printf("%f", cosine_similarity(&emb_creat, &emb_pen));
    return 0;
}
"""


def _prepare(tmp_path, text):
    src = tmp_path / "src"
    src.mkdir()
    target = src / "flux_llama.c"
    target.write_text(text)
    return target


def _run_patch(tmp_path):
    result = subprocess.run(
        [sys.executable, SCRIPT],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result


class TestPatchScript:
    def test_lambda_declaration_is_removed(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        patched = target.read_text()
        assert "auto float cosine_similarity" not in patched

    def test_lambda_body_is_removed(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        patched = target.read_text()
        assert "\n    Cosine similarity between embeddings\n" not in patched
        assert "    };" not in patched

    def test_a_real_cosine_function_is_inserted(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        patched = target.read_text()
        assert "static float cosine_sim(BytecodeEmbedding* a, BytecodeEmbedding* b)" in patched
        assert patched.count("static float cosine_sim(") == 1

    def test_the_function_is_defined_before_main(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        patched = target.read_text()
        assert patched.index("static float cosine_sim(") < patched.index("int main(void) {")

    def test_call_sites_are_renamed(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        patched = target.read_text()
        assert "cosine_similarity(" not in patched
        assert "cosine_sim(&emb_cons, &emb_creat)" in patched
        assert "cosine_sim(&emb_cons, &emb_pen)" in patched
        assert "cosine_sim(&emb_creat, &emb_pen)" in patched

    def test_running_the_patch_twice_is_idempotent(self, tmp_path):
        target = _prepare(tmp_path, LAMBDA_SOURCE)
        _run_patch(tmp_path)
        once = target.read_text()
        _run_patch(tmp_path)
        twice = target.read_text()
        assert twice == once
        assert twice.count("static float cosine_sim(") == 1

    def test_patching_the_shipped_source_changes_nothing(self, tmp_path):
        shipped = os.path.join(REPO_ROOT, "src", "flux_llama.c")
        original = open(shipped, encoding="utf-8").read()
        target = _prepare(tmp_path, original)
        _run_patch(tmp_path)
        assert target.read_text() == original

    def test_the_shipped_source_already_has_the_real_function(self):
        shipped = os.path.join(REPO_ROOT, "src", "flux_llama.c")
        content = open(shipped, encoding="utf-8").read()
        assert content.count("static float cosine_sim(") == 1
        assert "auto float cosine_similarity" not in content
