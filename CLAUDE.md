# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- **OS**: Windows 10 Home (Version 22H2, Build 19045.6466)
- **Shell**: PowerShell 7 (`pwsh`)
- **Git**: Git Bash (used by Claude for file operations)

## Command Handling

Use PowerShell 7 (`pwsh`) for all system commands:

- List files: `Get-ChildItem` (or `ls` within `pwsh`)
- Create directory: `New-Item -ItemType Directory -Path "dir"`
- Read file: `Get-Content "file"`
- Find text: `Select-String -Path "file" -Pattern "regex"`
- Execute script: `.\script.ps1`
- Environment variables: `$env:VARIABLE_NAME`

## Pathing

Use Windows-style paths (e.g., `C:\Users\Name\Project`). Use forward slashes `/` where applicable for compatibility with git bash if needed, but prioritize Windows native paths.

## Notes

This is a parent directory containing multiple project subdirectories. Navigate to the specific project directory you wish to work on.