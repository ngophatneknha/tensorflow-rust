# Reporting a security issue

Please contact the repository owner privately using the email on
[their GitHub profile](https://github.com/ngophatneknha). Use the subject
`[tensorflow-rust] Security report`. Please keep details out of public issues,
pull requests and CI logs while the report is being reviewed.

Include the commit or wheel version, operating system, affected API, observed impact
and the smallest example that demonstrates the problem. Use synthetic data. Remove
credentials, proprietary models, private paths and personal data.

The project is in preview. Reports against the current source are welcome.
There are no maintained release branches yet. Use trusted source checkouts and
checkpoints. Checkpoint parsing and tensor allocation do not enforce a memory quota.

For ordinary calculation errors, installation failures and documentation problems,
use the [public issue tracker](https://github.com/ngophatneknha/tensorflow-rust/issues).
