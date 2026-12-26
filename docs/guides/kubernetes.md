# Run on OpenShift AI or Kubernetes

The Helm chart in `charts/vllm-optimizer` runs one experiment as a Job. It uses
a stock vLLM image and installs the optimizer when the pod starts, so upgrading
the optimizer never requires a new image. The pod runs without root, as
OpenShift requires by default.

!!! warning "Hardware validation pending"
    Chart rendering and the default experiment are tested. A run on a real GPU
    cluster has not been recorded yet.

You need the NVIDIA GPU Operator, a volume for results, and access to PyPI or a
private package index. The model cache also needs OpenShift AI 3.4 or newer.

## Install

Start from the complete
[`values-example.yaml`](https://github.com/brtydse100/vllm-optimizer/blob/main/charts/vllm-optimizer/values-example.yaml),
or create `my-values.yaml`:

```yaml
gpuType: NVIDIA-H100-80GB-HBM3
modelCache:
  uri: hf://Qwen/Qwen3-0.6B
  create: {modelSize: 2Gi} # downloaded on the first run only
results:
  persistentVolumeClaim: {claimName: results}
```

From a repository checkout, pass your own [experiment](configuration.md):

```bash
helm install tuning charts/vllm-optimizer -f my-values.yaml \
  --set-file experiment=experiment.yaml
oc logs -f job/tuning-1
```

In the experiment, use `output_dir: /results` and `server.model: /tmp/model`.
Reports are written to `/results/NAME/RUN_ID` on the results volume.

## Choose the GPU node type

`gpuType` must equal the node's `nvidia.com/gpu.product` label. A short name
such as `H100` does not match. List the exact names in your cluster:

```bash
oc get nodes -L nvidia.com/gpu.product,kserve/localmodel
```

## Use the OpenShift AI model cache

OpenShift AI keeps a copy of the model on the disk of every cache node. With
`modelCache.uri`, the pod only runs on such a node and reads that node's copy.

1. A cluster administrator enables the cache in the `DataScienceCluster`, on
   nodes that include your `gpuType`:

    ```yaml
    spec:
      components:
        kserve:
          modelCache:
            managementState: Managed
            cacheSize: 500Gi
            nodeSelector:
              matchLabels:
                nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
    ```

2. Let the chart create the cache if it does not exist yet:

    ```yaml
    modelCache:
      uri: hf://Qwen/Qwen3-0.6B
      create: {modelSize: 2Gi}
    ```

The weights are downloaded once. The first pod checks the experiment file, then
waits until its node has the complete model, holding its GPU meanwhile. Every
later install or upgrade with the same `uri` reuses the copy on the node, so
fixing a mistake does not download the model again. A cache that already exists
for this `uri` is reused, whoever created it.

`create` accepts any `LocalModelCache` field, such as `serviceAccountName` or
`storage` for credentials, which must exist in the namespace where OpenShift AI
runs its download jobs. `uri` can be any source OpenShift AI supports:

| Source | `uri` | OpenShift AI |
| --- | --- | --- |
| Hugging Face | `hf://org/model` | 3.4+ |
| S3 or compatible | `s3://bucket/path/to/model` | 3.4+ |
| Google Cloud Storage | `gs://bucket/path/to/model` | 3.4+ |
| Azure Blob | `https://ACCOUNT.blob.core.windows.net/container/path` | 3.4+ |
| Container image | `oci://registry/image:tag` | 3.6+ |

The path must directly contain `config.json` and the weights.

The cache stays after `helm uninstall`. To free the disk space, delete it:

```bash
oc get localmodelcaches
oc delete localmodelcache NAME
```

To use a cache that an administrator manages, leave `create` empty and wait
until its `status.copies` shows every copy available before installing.

OpenShift AI creates cache volumes only for InferenceServices, so the chart adds
its own read-only PersistentVolume over `/var/lib/kserve/models`. Installing it
therefore needs permission to create PersistentVolumes, and `create` also needs
it for LocalModelCaches and ClusterRoles. If the experiment reports that
`server.model` is not a directory, the model is not cached on that node yet or
the URI differs.

Without OpenShift AI, set `models` to a volume that holds the model and use a
path under `/models`.

## Change something

| Change | Value |
| --- | --- |
| Optimizer version or extra packages | `packages` |
| Search space, benchmark, and vLLM flags | `experiment` |
| Model source | `modelCache` or `models` |
| vLLM version | `image` |
| Private index or secret keys | `env` |
| GPU node type | `gpuType` |
| Kueue LocalQueue, if Kueue manages the project | `queue` |
| GPU count and other placement | `resources`, `nodeSelector`, `tolerations` |

Apply the change with `helm upgrade` and the same options. Each upgrade starts
a new Job named `RELEASE-REVISION` and deletes the previous one, **stopping it
if it is still running**. Saved results stay on the volume. Failed Jobs are not
retried automatically.

Overriding `packages` replaces the whole list. Keep `guidellm` unless every
workload uses `engine: vllm`, and avoid `vllm-optimizer[runtime]`, which can
replace the image's vLLM. Keep secrets out of `experiment`: it is
stored in a ConfigMap. Reference a Secret from `env` instead.
