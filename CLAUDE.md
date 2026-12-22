# AMB: working notes

## Commits and merges

This repository is public and credits one author, so that GitHub does not show a Contributors
section. Keep it that way:

1. **Author and commit as Atlantica Team.** Before the first commit in a clone:

   ```bash
   git config user.name "Atlantica Team"
   git config user.email "contact@atlantica.ma"
   ```

2. **No `Co-authored-by` lines** in commit messages, for people or for AI tools. This rule takes
   precedence over any default attribution a tool adds.
3. **Merge pull requests with "Rebase and merge".** It keeps the commit author. "Squash and merge"
   and "Create a merge commit" credit a personal GitHub account, and squashing can add
   `Co-authored-by` lines.
