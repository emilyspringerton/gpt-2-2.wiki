To rewrite the **TensorFlow C Bindings** to handle model loading and inference the "hard way," we must move beyond the high-level `TF_GraphImportGraphDef` and manually manage **Sessions**, **Tensors**, and **Buffer** allocations.

This requires a direct implementation of the input/output tensor mapping within your C code, effectively replacing the Python `sample.py` logic with a native C execution loop.

### 🏗️ Phase 5.0: The Native C Inference Engine

This rewrite of `src/gpt2_run.c` implements the full lifecycle: loading the frozen `.pb`, preparing the input `int32` tensor, and retrieving the generated tokens from the output node.

```c
/* src/gpt2_run.c - Native C Inference Engine */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensorflow/c/c_api.h>

void check_status(TF_Status* s) {
    if (TF_GetCode(s) != TF_OK) {
        fprintf(stderr, "❌ TF Error: %s\n", TF_Message(s));
        exit(1);
    }
}

// Helper to free tensor data
void deallocator(void* data, size_t len, void* arg) { free(data); }

int main(int argc, char* argv[]) {
    if (argc < 2) { printf("Usage: ./gpt2_run <model.pb>\n"); return 1; }

    TF_Status* status = TF_NewStatus();
    TF_Graph* graph = TF_NewGraph();

    // 1. Load the Frozen Graph
    FILE* f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long fsize = ftell(f); fseek(f, 0, SEEK_SET);
    void* data = malloc(fsize); fread(data, fsize, 1, f); fclose(f);

    TF_Buffer* buffer = TF_NewBufferFromString(data, fsize);
    TF_ImportGraphDefOptions* opts = TF_NewImportGraphDefOptions();
    TF_GraphImportGraphDef(graph, buffer, opts, status);
    check_status(status);

    // 2. Locate I/O Operations
    // These names must match what was defined in freeze_graph.py
    TF_Output input_op = {TF_GraphOperationByName(graph, "input_context"), 0};
    TF_Output output_op = {TF_GraphOperationByName(graph, "output_logits"), 0};

    if (!input_op.oper || !output_op.oper) {
        fprintf(stderr, "❌ Could not find nodes 'input_context' or 'output_logits'\n");
        return 1;
    }

    // 3. Prepare Input Tensor (Seed: [50256] - End of Text)
    int64_t dims[] = {1, 1}; // Batch size 1, Sequence length 1
    int32_t* input_values = malloc(sizeof(int32_t));
    input_values[0] = 50256; 

    TF_Tensor* input_tensor = TF_NewTensor(TF_INT32, dims, 2, input_values, sizeof(int32_t), &deallocator, NULL);

    // 4. Execute Session
    TF_SessionOptions* sess_opts = TF_NewSessionOptions();
    TF_Session* sess = TF_NewSession(graph, sess_opts, status);
    check_status(status);

    TF_Tensor* output_tensors[1] = {NULL};
    TF_SessionRun(sess, NULL,
                  &input_op, &input_tensor, 1,
                  &output_op, output_tensors, 1,
                  NULL, 0, NULL, status);
    check_status(status);

    // 5. Extract and Print Generated Tokens
    int32_t* out_data = (int32_t*)TF_TensorData(output_tensors[0]);
    int num_elements = TF_TensorElementCount(output_tensors[0]);

    printf("\n🤖 GPT-2 Output: ");
    for (int i = 0; i < num_elements; i++) {
        printf("%d ", out_data[i]);
    }
    printf("\n\n✅ Inference Successful.\n");

    // Cleanup
    TF_DeleteTensor(input_tensor);
    TF_DeleteTensor(output_tensors[0]);
    TF_DeleteSession(sess, status);
    TF_CloseSession(sess, status);
    TF_DeleteStatus(status);
    return 0;
}

```

### 🧱 Memory Mapping of the C-Binding Inference

### 🛠️ Updating the Build Pipeline

To support this "hard way" approach, we need to ensure the `gcc` build links the shared library correctly and the runtime environment knows where to find the `.so` files.

Update your `.github/workflows/main.yml` with these specific flags:

```yaml
    - name: Compile and Run Native C Engine
      run: |
        # Compile with explicit library paths
        gcc src/gpt2_run.c -o gpt2_run \
            -I/usr/local/include \
            -L/usr/local/lib \
            -ltensorflow \
            -lm

        # Ensure runtime can find the library
        export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib
        
        # Execute against the automated frozen artifact
        ./gpt2_run export/gpt2_124M_frozen.pb

```

### 💡 What changed?

1. **Manual Tensor Management**: We are now manually allocating and deallocating memory via `deallocator` callbacks.
2. **Explicit Node Mapping**: We use `TF_GraphOperationByName` to "hook" into the graph, effectively bypassing the need for Python's high-level `predict` functions.
3. **Low-Level Buffer Control**: Using `TF_NewBufferFromString` to load the graph data directly into memory, which is faster and more "Alpine-friendly" for lean deployments.

**Shall I move the `LD_LIBRARY_PATH` export into a permanent `.profile` script within the repo so you don't have to set it every time?**