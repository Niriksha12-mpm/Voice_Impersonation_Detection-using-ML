<#
PowerShell helper: push_to_github.ps1
Usage examples:
  # Quick push (commit message prompted)
  .\scripts\push_to_github.ps1

  # Provide remote URL and commit message
  .\scripts\push_to_github.ps1 -RemoteUrl "https://github.com/OWNER/REPO.git" -CommitMessage "Initial commit"

Parameters:
  -RemoteUrl  : (optional) remote URL to set for origin
  -BranchName : (optional) local branch to push as remote main (default: main)
  -CommitMessage: (optional) commit message to use when committing staged/unstaged files
  -DryRun     : switch to print actions without executing
#>
param(
  [string]$RemoteUrl = '',
  [string]$BranchName = 'main',
  [string]$CommitMessage = '',
  [switch]$DryRun
)

function Run([string]$cmd){
  Write-Host "$ $cmd"
  if(-not $DryRun){
    iex $cmd
n  }
}

# Check git
if(-not (Get-Command git -ErrorAction SilentlyContinue)){
  Write-Error "git not found in PATH. Install Git before running this script."
  exit 1
}

# Show status
Write-Host "Repository status:"
if(-not $DryRun){ git status --porcelain; }

# Stage all changes
if(-not $DryRun){ git add . }

# Commit if there are staged changes
$hasChanges = (git status --porcelain) -ne ''
if($hasChanges){
  if(-not $CommitMessage){
    $CommitMessage = Read-Host "Enter commit message (leave blank to use 'Update')"
    if(-not $CommitMessage){ $CommitMessage = 'Update project' }
  }
  Run "git commit -m \"$CommitMessage\""
} else {
  Write-Host "No changes to commit."
}

# Set remote if provided
if($RemoteUrl){
  $exists = (git remote) -contains 'origin'
  if($exists){
    Run "git remote set-url origin $RemoteUrl"
  } else {
    Run "git remote add origin $RemoteUrl"
  }
}

# Ensure branch name exists locally; default to current branch if not found
$current = git rev-parse --abbrev-ref HEAD
if(-not (git show-ref --verify --quiet refs/heads/$BranchName)){
  Write-Host "Local branch '$BranchName' not found. Will push current branch '$current' to remote '$BranchName'."
  $pushSource = 'HEAD'
} else {
  $pushSource = $BranchName
}

# Rename local branch to main if user wants (optional)
# Push
Run "git push -u origin $pushSource:$BranchName"

Write-Host "Done. If push required authentication, complete it when prompted by Git or configure 'gh auth login'." > $null
