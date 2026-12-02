# Trains and evaluates the two GloVe experiments.
# GloVe has no tuned file of its own, so each run uses Word2Vec's tuned hyperparameters
# (same 300-D word vectors), passed explicitly. Training stops early once validation loss
# has not improved for 3 epochs, keeping the best epoch's weights.
$date = Get-Date -Format "MM-dd-yyyy"
$tuned = "src\artifacts\tuned_params"
$runs = @(
    @("cnn_glove_ent_converged_$date", "cnn_embed", 3, 1, "$tuned\WVCE-Best.json"),
    @("cnn_glove_cos_converged_$date", "cnn_embed", 3, 2, "$tuned\WVCs-Best.json")
)
foreach ($r in $runs) {
    Write-Host "=== Training $($r[0])"
    .venv\Scripts\python -u -m src.train $r[0] $r[1] $r[2] $r[3] $r[4]
    if ($LASTEXITCODE -ne 0) { Write-Host "Training failed for $($r[0])"; break }
    Write-Host "=== Evaluating $($r[0])"
    .venv\Scripts\python -m src.evalutate "$($r[0])_model"
    if ($LASTEXITCODE -ne 0) { Write-Host "Evaluation failed for $($r[0])"; break }
}
