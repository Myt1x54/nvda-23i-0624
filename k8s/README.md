# NVDA app on kind (k8s)

Prerequisites: a kind cluster named `mlops`, and the image built locally as `nvda-app:local`.

```bash
kind load docker-image nvda-app:local --name mlops
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
# secret.example.yaml is applied with empty values = offline mode.
# For replay mode: copy to k8s/secret.yaml, fill in, apply it (never commit it).
kubectl -n nvda rollout status deploy/nvda-app
kubectl -n nvda port-forward svc/nvda-app 8000:8000
```

Then check `http://localhost:8000/health`, `/ready`, `/prediction/latest`, `/metrics`.

Scaling note: the deployment is intentionally single-replica (`Recreate`) because
submissions must be exactly-once per event and state is SQLite on a RWO volume.
The scale demo uses `kubectl -n nvda scale deploy/nvda-app --replicas=0` then
`--replicas=1` as a restart-with-persistence test.

Evidence for the k8s runs goes in `evidence/k8s/`.
