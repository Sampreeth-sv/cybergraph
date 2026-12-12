# Windows, Tailscale, and JMeter

These instructions apply to the primary `latest` project. The Flask server
defaults to loopback and port 5000; it is not intended to be exposed through a
router or to the public internet.

## Start CyberGraph

Open PowerShell in the primary project directory:

```powershell
Set-Location 'C:\Users\LENOVO\Downloads\major_project (1)\latest'
$env:CYBERGRAPH_HOST = '127.0.0.1'
$env:CYBERGRAPH_PORT = '5000'
$env:CYBERGRAPH_COOKIE_SECURE = '0'
python app.py
```

On the first administrator login, CyberGraph creates a random token at
`$env:LOCALAPPDATA\CyberGraph\admin-token.txt`. Read it locally:

```powershell
Get-Content "$env:LOCALAPPDATA\CyberGraph\admin-token.txt"
```

Keep the token private. Do not send it to team members or paste it into logs or
support tickets. Browser administrator sessions expire after eight hours.
Approvals are stored separately in `data\access_control.db`, expire after 90
days, and are limited to three viewer devices. Sessions and pending requests
are in memory and end when the server restarts.

## Remote access with Tailscale

Install and sign in to Tailscale on the server and each team member's device.
Keep Tailscale access restricted to the intended tailnet. Do not configure
router port forwarding or bind the server to a public address.

For private HTTP access, bind Flask only to the server's Tailscale IPv4 address
(find it with `tailscale ip -4`):

```powershell
$env:CYBERGRAPH_HOST = '100.x.y.z'
$env:CYBERGRAPH_PORT = '5000'
python app.py
```

If Windows Firewall blocks access, open an elevated PowerShell and add a rule
limited to Tailscale's CGNAT range:

```powershell
New-NetFirewallRule `
  -DisplayName 'CyberGraph from Tailscale only' `
  -Direction Inbound -Action Allow -Protocol TCP -LocalPort 5000 `
  -RemoteAddress 100.64.0.0/10 -Profile Any
```

Verify the server's Windows network profile is Private, and remove this rule
when remote access is no longer needed:

```powershell
Remove-NetFirewallRule -DisplayName 'CyberGraph from Tailscale only'
```

Each viewer opens `http://100.x.y.z:5000` using the server's actual Tailscale
IP, requests access, and waits for an administrator to approve the device in
the dashboard. Approve only the three intended team devices. Viewers do not
receive the administrator token and cannot change stream modes or administer
other devices/firewall actions. A viewer can use **Forget this device** to
revoke that device's own approval.

Do not treat the physical Wi-Fi/Ethernet adapter as a capture point for
Tailscale's encrypted tunnel. Select the Tailscale interface in CyberGraph
when you specifically need to observe packets visible on that interface;
captured packets are still encrypted tunnel traffic unless capture occurs at
an appropriate endpoint.

For HTTPS, use a supported Tailscale HTTPS/Serve setup in front of the
loopback-bound app and set `CYBERGRAPH_COOKIE_SECURE=1`. Confirm that the
browser's origin and the host seen by Flask match before relying on the
deployment. The app deliberately does not trust arbitrary forwarded-proxy
headers. Direct Tailscale HTTP is private to the tailnet but does not provide
browser-level TLS.

## Select and verify a packet-capture interface

Install Npcap with loopback support and run the server with the required
permissions. Enumerate interfaces from the project environment:

```powershell
python -c "from live_capture import list_interfaces; [print(item) for item in list_interfaces()]"
```

Copy the exact interface description from the output, then configure it before
starting CyberGraph:

```powershell
$env:CYBERGRAPH_CAPTURE_IFACE = 'Software Loopback Interface 1'
```

`Software Loopback Interface 1` is the loopback interface currently reported on
this Windows host; interface descriptions vary. The current enumeration also
shows a Realtek Wi-Fi adapter and no Tailscale adapter. Therefore, remote
Tailscale capture is not configured or verified on this host. Install/sign in
to Tailscale, re-enumerate interfaces, and select the interface that is
actually present before attempting that test. Do not assume the physical
adapter sees inner Tailscale traffic.

Do not leave the interface unset or assume Scapy's default interface is correct.
The dashboard reports the chosen interface, packets observed, IPv4 packets,
active/finalized flows, and capture errors. Packet visibility, flow finalization,
and inference are distinct stages; a nonzero packet count alone does not prove
that a flow was extracted or classified.

## Controlled JMeter capture check

The included `scripts\jmeter_health_test.jmx` sends five low-rate requests from
one approved viewer to `GET /api/testing/health`. This endpoint is intentionally
read-only and requires an approved device cookie. It does not generate an alert
or inherently represent an attack.

For localhost testing, keep the server bound to `127.0.0.1`, configure the
loopback interface description reported by Scapy (currently
`Software Loopback Interface 1`), then start CyberGraph:

```powershell
Set-Location 'C:\Users\LENOVO\Downloads\major_project (1)\latest'
$env:CYBERGRAPH_HOST = '127.0.0.1'
$env:CYBERGRAPH_CAPTURE_IFACE = 'Software Loopback Interface 1'
python app.py
```

In another PowerShell window:

```powershell
Set-Location 'C:\Users\LENOVO\Downloads\major_project (1)\latest'
jmeter -t scripts\jmeter_health_test.jmx
```

In JMeter's Test Plan **User Defined Variables**, set `target_host` to
`127.0.0.1`, and `viewer_device_token` to the approved viewer browser's
`cybergraph_device_token` cookie value. Obtain that device cookie locally from
the browser's developer tools only after administrator approval. Treat it as a
credential: enter it only in the local JMeter GUI, do not save/export the plan
with the value, and do not put it in a URL, command-line argument, result file,
or shared log. The included JMX contains only a placeholder.

Start the low-rate test in the JMeter GUI. For a remote teammate, use the
server's Tailscale IPv4 as `target_host`; the viewer device cookie is the
authorization. Keep result logging local and avoid recording request cookies.

Inspect the dashboard's packet and finalized-flow counters and server logs for
capture/extraction errors. Wait for the TCP flows to close or time out before
judging finalization. If packets are not observed, verify Npcap loopback
installation, the selected interface description, and capture permissions.
Do not claim capture works until the counters demonstrate observed packets and
finalized flows on this machine.

For a remote JMeter client, target the server's Tailscale address and configure
the server to capture on its Tailscale interface. Confirm that Windows Firewall
allows the connection only from the tailnet and that CyberGraph reports the
correct interface. A physical adapter is not a substitute for the Tailscale
interface.

CyberGraph does not automatically label JMeter requests as attacks. Flow
feature extraction and model inference depend on what the selected interface
actually exposes and whether the observed flow can be finalized. Firewall
actions remain in dry-run mode. A successful health response/request is not a
threat detection; only the real model's flow result can create a detection.

## Level 3, SHAP, and response acceptance

The health plan above verifies connectivity only; it is not an attack pattern
and is not expected to create a Level 3 alert. Do not treat request counts,
JMeter activity, or synthetic-flow results as a live attack detection.

For an authorized live-capture acceptance run:

1. Record the selected interface and initial packet/flow counters from the
   dashboard. Start capture explicitly on the interface that can see the
   test client's traffic.
2. Run only the agreed, low-rate JMeter test against the CyberGraph host.
   Verify packet counters increase, then wait for the TCP flow to close or
   time out. Verify a finalized flow is reported before checking inference.
3. Confirm the flow passed the canonical 47-feature validation and existing
   XGBoost, Autoencoder, GNN/temporal, fusion, and risk pipeline. A packet
   count or successful HTTP response alone is not evidence of inference.
4. If the detector classifies the flow, verify its actual source/destination,
   ports, protocol, scores, level, and `LIVE_CAPTURE` source in the shared
   feed. Do not alter thresholds or create an alert when no detection occurs.
5. For an event with an applicable SHAP explanation, verify the displayed
   top feature names/values. If SHAP is unavailable, the dashboard must say
   so rather than imply that saliency is a SHAP result.
6. Confirm the same incident and explanation are visible in both the admin
   and approved viewer dashboards. The viewer's block control must be
   disabled. Only the admin can select **BLOCK IP**; the admin must confirm
   the source address. The response is DRY-RUN, is linked to that incident,
   and should appear in both dashboards' response history.

Mark this real-traffic acceptance as **not verified** unless packet capture,
flow finalization, inference, and shared incident display were observed on
the actual Windows server and client. If the model does not produce a Level 3
detection, record the last stage reached and the model's actual result; do not
force a Level 3 event to complete the checklist.

## Optional synthetic model test

Synthetic records are separate from packet capture and are disabled unless
explicitly enabled. They require administrator authentication and run through
the actual model stack, but do not validate packet visibility or JMeter capture.
In a separate PowerShell window, configure the same administrator token used
for the local browser session:

```powershell
$env:CYBERGRAPH_ADMIN_TOKEN = Get-Content "$env:LOCALAPPDATA\CyberGraph\admin-token.txt" -Raw
$env:CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION = '1'
python scripts\simulate_live_attacks.py --count 1 --category Fuzzer
```

Unset the opt-in after testing:

```powershell
Remove-Item Env:CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION
Remove-Item Env:CYBERGRAPH_ADMIN_TOKEN
```

## Rollback

Stop CyberGraph with **Ctrl+C**. If the Windows Firewall rule was added, remove
it with the command above. Closing the PowerShell window also clears its
environment-variable overrides. Keep `data\access_control.db` unless you
intentionally want to discard viewer approvals.

The pre-implementation checkpoint is branch
`checkpoint/cybergraph-before-implementation`, commit
`c946b1f98e98c39d55b706b2beca7fab3322ef5b`. After backing up the current
worktree, tracked implementation files can be restored individually from that
checkpoint; remove only implementation-created untracked files after verifying
their exact paths. Do not restore or delete `data\incidents.db`, the reference
project, or pre-existing candidate/audit files.
