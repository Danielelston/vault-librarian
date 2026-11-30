# Reporting security issues

Please keep vault contents, paths, private folder names, credentials, and undo logs out of public
issues. Use the repository's **Security → Report a vulnerability** option for a private report when
GitHub private reporting is enabled. If that option is unavailable, open an issue requesting a private
contact route without describing the vulnerability or including personal data.

Include the affected version or commit, operating system and filesystem, expected behavior, and a
minimal reproduction using invented notes in a temporary vault. Filesystem race reports should include
the ordering of editor saves or symlink replacements. Never submit a real vault or credentials.

The project is pre-release. Security fixes target the current main branch; there are no maintained
older release branches. Upgrade before retrying a report, and retain your existing `.librarian/`
state so earlier changes remain recoverable. See README.md for recovery and filesystem limits.
