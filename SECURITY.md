# Security

Report a vulnerability privately through GitHub: open the repository's Security tab and choose
"Report a vulnerability". Please don't open a public issue for it.

Include what is affected, how to trigger it, and what an attacker gains.

The code calls model providers through litellm with keys you supply. It never stores keys, and
`gitleaks` scans every commit for credentials.
