import re
with open('src/flux_llama.c', 'r') as f:
    content = f.read()

# Replace the lambda with a real function
content = content.replace(
    '    /* Cosine similarity between embeddings */\n    auto float cosine_similarity = [](BytecodeEmbedding* a, BytecodeEmbedding* b) -> float {',
    '    /* Cosine similarity between embeddings */'
)
content = content.replace(
    '''    Cosine similarity between embeddings
    float dot = 0, mag_a = 0, mag_b = 0;
    for (int i = 0; i < EMBEDDING_DIM; i++) {
    dot += a->vector[i] * b->vector[i];
    mag_a += a->vector[i] * a->vector[i];
    mag_b += b->vector[i] * b->vector[i];
    }
    return dot / (sqrtf(mag_a) * sqrtf(mag_b) + 1e-8f);
    };''',
    ''
)

# Add a proper function before main
cosine_func = '''
static float cosine_sim(BytecodeEmbedding* a, BytecodeEmbedding* b) {
    float dot = 0, mag_a = 0, mag_b = 0;
    for (int i = 0; i < EMBEDDING_DIM; i++) {
        dot += a->vector[i] * b->vector[i];
        mag_a += a->vector[i] * a->vector[i];
        mag_b += b->vector[i] * b->vector[i];
    }
    return dot / (sqrtf(mag_a) * sqrtf(mag_b) + 1e-8f);
}
'''
if "static float cosine_sim(" not in content:
    content = content.replace('int main(void) {', cosine_func + '\nint main(void) {')
content = content.replace('cosine_similarity(&emb_cons, &emb_creat)', 'cosine_sim(&emb_cons, &emb_creat)')
content = content.replace('cosine_similarity(&emb_cons, &emb_pen)', 'cosine_sim(&emb_cons, &emb_pen)')
content = content.replace('cosine_similarity(&emb_creat, &emb_pen)', 'cosine_sim(&emb_creat, &emb_pen)')

with open('src/flux_llama.c', 'w') as f:
    f.write(content)
print("Fixed")
