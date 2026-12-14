# Pilot 4: spiking TCN (two thresholds) and non-spiking twin, 3 jobs in parallel on the GPU
$env:PYTHONIOENCODING = 'utf-8'
$py = 'D:\Anaconda\envs\icuppg\python.exe'
$s = 'F:\icu-ppg\biomim\s05_train.py'
$L = 'F:\icu-ppg\biomim\out\logs'
$jobs = @(
    @('--model', 'snn', '--alpha', '0.25', '--tag', '_p4'),
    @('--model', 'snn', '--alpha', '0.5', '--tag', '_p4'),
    @('--model', 'twin', '--alpha', '0.25', '--tag', '_p4')
)
$procs = @()
$i = 0
foreach ($j in $jobs) {
    $a = @('-I', $s, '--front', 'raw_lc', '--epochs', '12', '--skip_robust') + $j
    $procs += Start-Process -FilePath $py -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$L\p4_$i.log" -RedirectStandardError "$L\p4_$i.err"
    $i++
}
$procs | Wait-Process
