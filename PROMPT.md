Here is my MLOps project task: [PASTE THE FULL TASK]

Work as follows:
- You (Opus) plan only. Implementation is done by Sonnet after I approve the plan.
- For small, simple tasks (YAML, Dockerfiles, K8s manifests, configs, boilerplate), delegate to the quick-coder sub-agent (Haiku). Give it a short, precise brief with the exact file paths and contract values. It should not re-read the whole project.
- Use Sonnet for main code (training, API, Airflow DAG, MLflow logic) and for debugging.

1. Make a plan, then create:
   - CLAUDE.md: project overview, tech stack, folder structure, and a CONTRACT
     (file paths, ports, env vars, model names, MLflow URIs, image names, K8s names)
   - plan.md: numbered steps S0, S1, S2… grouped into stages, each marked
     ⏳ pending or ✅ done, each with a one-line command that verifies it works,
     and which model or agent does it (Sonnet / quick-coder)
   - decisions.md: every decision numbered D0, D1… with a one-line reason

2. Build one stage at a time. After each stage:
   - update plan.md status and decisions.md
   - give me a 2–3 line summary and the verify command
   - stop and wait for my OK

3. Order: working core first (model + MLflow → API with /predict and /metrics →
   Docker → Kubernetes → Prometheus + Grafana), then Airflow (drift / seasonal
   model switching) and CI/CD. Keep everything minimal and working.

4. When an error happens, read only the relevant error lines, not whole logs.

If context is cleared, re-read CLAUDE.md, plan.md and decisions.md and
continue from the first pending step.
