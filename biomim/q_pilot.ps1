# Generic pilot launcher: each line of the job file is one argument string; all run in parallel on the GPU.
# usage: powershell -File q_pilot.ps1 <prefix> "<args1>" "<args2>" ...
$env:PYTHONIOENCODING = 'utf-8'
$py = 'D:\Anaconda\envs\icuppg\python.exe'
$s = 'F:\icu-ppg\biomim\s05_train.py'
$L = 'F:\icu-ppg\biomim\out\logs'
$prefix = $args[0]
$procs = @()
$i = 0
foreach ($j in $args[1..($args.Count - 1)]) {
    $a = "-I $s --skip_robust $j"
    $procs += Start-Process -FilePath $py -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$L\${prefix}_$i.log" -RedirectStandardError "$L\${prefix}_$i.err"
    $i++
}
$procs | Wait-Process
