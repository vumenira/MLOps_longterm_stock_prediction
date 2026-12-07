# cluster-deployment Specification

## Purpose
Brings the serving system up on a local Kubernetes cluster from a clean clone with one command, with images traceable to a commit and the model coming from a tracking server inside the cluster.

## Requirements

### Requirement: Images tagged with the commit
The ML and LLM images SHALL be built from the repository by a documented command, tagged with the git commit, and SHALL carry the commit in an environment variable that the services report on `/health/ready`. The build SHALL refuse a working tree with uncommitted changes.

#### Scenario: Build on a clean tree
- **WHEN** the build command runs on commit `abc1234`
- **THEN** images `ml-service:abc1234` and `llm-service:abc1234` exist in the cluster and the running pods report `abc1234`

#### Scenario: Uncommitted changes
- **WHEN** the working tree has uncommitted changes
- **THEN** the build stops and names the reason

### Requirement: Kubernetes objects per service
Each service SHALL run as a Deployment behind a Service, with readiness and liveness probes on its health endpoints, settings from a ConfigMap and credentials from a Secret; no credential SHALL be stored in the repository or the image.

#### Scenario: Secret absent from git
- **WHEN** the repository is searched for the Databricks token
- **THEN** it is not found, and the pods read it from the Secret

### Requirement: Tracking server in the cluster
A tracking server SHALL run in the cluster as a Deployment with a persistent volume, reachable from the ML service by its cluster DNS name.

#### Scenario: Registry survives a restart
- **WHEN** the tracking server pod is deleted and recreated
- **THEN** the mirrored model versions and aliases are still there

### Requirement: Registry mirror from the source registry
Before the ML service starts, the system SHALL copy the Unity Catalog model version carrying the configured alias into the cluster registry, unless it is already there. It SHALL keep its lineage tags (`git_commit`, `data_version`, `benchmark`), record the source version, and set the same alias.

#### Scenario: Promoted version mirrored on restart
- **WHEN** `champion` is moved to version 10 in Unity Catalog and the ML Deployment is restarted
- **THEN** the cluster registry has a version tagged with source version 10 and the alias `champion` points to it

#### Scenario: Already mirrored
- **WHEN** the source version is already in the cluster registry
- **THEN** no artifacts are downloaded and only the alias is checked

### Requirement: One command brings the system up
One documented command SHALL start the cluster, build the images, create the Secret, deploy every component, wait for readiness and send a smoke request to `/predict` and `/ask`, exiting non-zero if any step fails.

#### Scenario: Clean clone
- **WHEN** a reviewer with the documented prerequisites runs the command on a clean clone
- **THEN** it ends with a successful prediction and answer and prints the elapsed time
