from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
K8S_DIR = BASE_DIR / "k8s"


def test_k8s_deployment_meets_warroom_cluster_laws():
    """Validates Cluster Laws: >=3 replicas, local image policy, limits, and /health probes."""
    deploy_path = K8S_DIR / "deployment.yaml"
    assert deploy_path.exists(), f"Missing manifest: {deploy_path}"

    manifest = yaml.safe_load(deploy_path.read_text(encoding="utf-8"))
    assert manifest["kind"] == "Deployment"
    assert manifest["spec"]["replicas"] >= 3, "Cluster Law: Deployment must run at least 3 replicas!"

    container = manifest["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "warroom-api:v1"
    assert container["imagePullPolicy"] == "Never", "k3d local imports require imagePullPolicy: Never"

    # UIK Ch. 2: Mandatory Resource Guardrails
    resources = container.get("resources", {})
    assert "requests" in resources and "limits" in resources, "Missing CPU/RAM requests or limits!"

    # Week 6 Payoff: Mandatory /health Readiness & Liveness Probes
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"

    # Read-only artifact volume mount
    mount = container["volumeMounts"][0]
    assert mount["mountPath"] == "/app/artifacts"
    assert mount["readOnly"] is True


def test_k8s_service_matches_deployment_selector():
    """Validates Service NodePort 30080 and exact label selector parity with Deployment."""
    deploy = yaml.safe_load((K8S_DIR / "deployment.yaml").read_text(encoding="utf-8"))
    svc = yaml.safe_load((K8S_DIR / "service.yaml").read_text(encoding="utf-8"))

    assert svc["kind"] == "Service"
    assert svc["spec"]["type"] == "NodePort"
    assert svc["spec"]["ports"][0]["nodePort"] == 30080
    assert svc["spec"]["selector"] == deploy["spec"]["selector"]["matchLabels"]
