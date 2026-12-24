# Run on Kubernetes

The Helm chart in `charts/vllm-optimizer` runs one experiment as a Job. It uses
a stock vLLM image and installs the optimizer when the pod starts, so upgrading
the optimizer never requires a new image.

!!! warning "Hardware validation pending"
    Chart rendering and the default experiment are tested. A run on a real GPU
    cluster has not been recorded yet.

You need a cluster with the NVIDIA device plugin, a volume for models, and a
volume for results. The pod needs access to PyPI or a private package index.

## Install

Create `my-values.yaml`, or start from the complete
[`values-example.yaml`](https://github.com/brtydse100/vllm-optimizer/blob/main/charts/vllm-optimizer/values-example.yaml):

```yaml
models:
  persistentVolumeClaim: {claimName: models}
results:
  persistentVolumeClaim: {claimName: results}
```

From a repository checkout, pass your own [experiment](configuration.md):

```bash
helm install tuning charts/vllm-optimizer -f my-values.yaml \
  --set-file experiment=experiment.yaml
kubectl logs -f job/tuning-1
```

In the experiment, use `output_dir: /results` and a model path under `/models`.
Reports are written to `/results/NAME/RUN_ID` on the results volume.

## Cache models

The models volume can already hold your model, or the chart can fill it from
Hugging Face:

```yaml
modelCache:
  - Qwen/Qwen3-0.6B
```

Each model is downloaded to `/models/ORG/NAME` before the experiment starts, so
set `server.model: /models/Qwen/Qwen3-0.6B`. Later runs reuse the files, but
still contact Hugging Face to check for updates; remove the entry to run
offline. The volume must be writable. For gated models, add `HF_TOKEN` to `env`
from a Secret.

## Change something

| Change | Value |
| --- | --- |
| Optimizer version or extra packages | `packages` |
| Search space, benchmark, and vLLM flags | `experiment` |
| Models to download and reuse | `modelCache` |
| vLLM version | `image` |
| Private index or secret keys | `env` |
| GPU count and placement | `resources`, `nodeSelector`, `tolerations` |

Apply the change with `helm upgrade` and the same options. Each upgrade starts
a new Job named `RELEASE-REVISION` and deletes the previous one, **stopping it
if it is still running**. Saved results stay on the volume. Failed Jobs are not
retried automatically.

Overriding `packages` replaces the whole list. Keep `guidellm` unless every
workload uses `engine: vllm`, and avoid `vllm-optimizer[runtime]`, which can
replace the image's vLLM. Keep secrets out of `experiment`: it is
stored in a ConfigMap. Reference a Secret from `env` instead.
