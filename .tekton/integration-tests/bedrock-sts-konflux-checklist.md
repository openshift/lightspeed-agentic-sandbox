# Bedrock STS sandbox E2E Konflux checklist

This repository now defines an optional STS scenario:

- `sandbox-integration-anthropic-bedrock-deepagents-sts`
- provider: `anthropic-bedrock-deepagents`
- credential secret: `bedrock-role-apitoken`

Konflux-side changes needed before the scenario can run successfully:

1. Create or update tenant secret `bedrock-role-apitoken` in `crt-nshift-lightspeed-tenant`.
   - Required keys:
     - `aws_access_key_id`
     - `aws_secret_access_key`
     - `role_arn`

2. Ensure the source AWS credentials can call STS for the configured role.
   - Required action on the source identity:
     - `sts:AssumeRole`
   - The target role trust policy must allow that source identity to assume the role.

3. Ensure the assumed role can invoke the Bedrock model used by the scenario.
   - Provider runtime model:
     - `global.anthropic.claude-haiku-5-5`
   - Minimum Bedrock permissions expected by the test:
     - `bedrock:InvokeModel`
     - `bedrock:InvokeModelWithResponseStream`
   - Include any required inference-profile resources for the account/region used by the test.

4. Apply the new `IntegrationTestScenario` resource from:
   - `.tekton/integration-tests/integration-test-scenarios/sandbox-integration-test-scenarios.yaml`

5. Verify the pipeline still mounts `$(params.credential-secret)` at `/var/run/credentials`.
   - The checked-in pipeline already does this for all scenarios.
   - The STS scenario depends on the mount exposing `role_arn` as `/var/run/credentials/role_arn`.

6. Trigger the optional scenario and confirm the runner creates/updates the in-cluster secret:
   - namespace: `openshift-lightspeed` unless overridden by `E2E_NAMESPACE`
   - secret: `llm-creds-bedrock`
   - expected keys:
     - `AWS_ACCESS_KEY_ID`
     - `AWS_SECRET_ACCESS_KEY`
     - `role_arn`

Do not print credential values in logs or PR comments. Inspect only key names, status, and non-secret metadata.
