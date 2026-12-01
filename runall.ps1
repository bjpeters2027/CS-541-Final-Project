# Trains and evaluates all five experiments.
# src.train applies each embedding experiment's file in src\artifacts\tuned_params automatically
# (cnn_noembed has none and uses its config), and stops early once validation loss has not
# improved for 3 epochs, keeping the best epoch's weights.
$date = Get-Date -Format "MM-dd-yyyy"
$runs = @(
    @("cnn_noembed_converged_$date",      "cnn_noembed", 0, 0),
    @("cnn_word2vec_ent_converged_$date", "cnn_embed",   1, 1),
    @("cnn_word2vec_cos_converged_$date", "cnn_embed",   1, 2),
    @("cnn_bert_ent_converged_$date",     "cnn_embed",   2, 1),
    @("cnn_bert_cos_converged_$date",     "cnn_embed",   2, 2)
)
foreach ($r in $runs) {
    Write-Host "=== Training $($r[0])"
    .venv\Scripts\python -u -m src.train $r[0] $r[1] $r[2] $r[3]
    if ($LASTEXITCODE -ne 0) { Write-Host "Training failed for $($r[0])"; break }
    Write-Host "=== Evaluating $($r[0])"
    .venv\Scripts\python -m src.evalutate "$($r[0])_model"
    if ($LASTEXITCODE -ne 0) { Write-Host "Evaluation failed for $($r[0])"; break }
}
