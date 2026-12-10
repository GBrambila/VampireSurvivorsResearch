# Desempenho do simulador e do PPO

O Ryzen 5 5600 tem seis núcleos e doze threads lógicas, com 31,9 GiB de RAM física. A GPU identificada é uma RTX 3060 de 12 GiB. O ambiente Python 3.12.6 usa NumPy 2.2.6, Gymnasium 1.2.3, Stable-Baselines3 2.7.1 e PyTorch 2.7.1+cpu. Os ensaios usam CPU e uma thread numérica por processo. A instalação atual não expõe CUDA. O CSV em vírgula atualizou a cada cerca de dois segundos e forneceu CPU (Tctl/Tdie). O cabeçalho disponível não inclui frequência efetiva ou indicador de throttling da CPU.

## PPO pareado

A bancada parte de F-latest com pesos e Adam intactos, na física corrigida e com o encoder legado. As 8.192 novas transições usam oito ambientes, rollout 512, minibatch 128 e quatro épocas. Há cinco seeds de desenvolvimento determinísticas em cada uma das três publicações, no início, em 4.096 e em 8.192 novas transições. O treino descartável alcançou 68,20 s no episódio mais longo. Estados tardios são medidos no painel separado.

| Revisão | Treino ativo, transições/s | Parede, transições/s | Avaliações | Pico de CPU (Tctl/Tdie) |
|---|---:|---:|---:|---:|
| Contact Fidelity V1 | 505,18 | 38,19 | 189,96 s | 67,8 °C |
| RL Performance V1 | 541,41 | 45,11 | 159,10 s | 68,1 °C |
| Consolidada, quatro processos de avaliação, mediana de duas execuções | 538,18 | 58,04 | 94,39 s | 72,5 °C |

Os hashes das três séries de episódios, dos pesos finais e do Adam coincidem nas quatro execuções com oito ambientes. Na consolidada, a taxa ativa variou de 534,31 a 542,04 e a taxa de parede de 57,71 a 58,37 transições/s. A taxa de parede mediana subiu 1,52× frente a Contact Fidelity V1 e 1,29× frente a Performance V1. A taxa ativa ficou na mesma faixa da Performance V1. As avaliações caíram de 159,10 para 92,05–96,72 s, uma redução de aproximadamente 41% pela mediana. A avaliação paralela usa cópias congeladas dos pesos e conserva a ordem das seeds. O ganho na taxa de parede desta bancada depende da cadência de três avaliações em apenas 8.192 transições. [Tempos, versões e hashes](benchmark-results.json)

Na Performance V1, 8,85 dos 15,13 s ativos foram de otimização. O restante inclui coleta, inferência, buffer e IPC. No caminho de atualização, o forward mediu 4,07 s, backward 3,20 s, Adam 0,78 s e amostragem do buffer 0,38 s. São tempos inclusivos quando as chamadas se aninham. A revisão consolidada reaproveita a cópia NumPy já isolada por minibatch no SB3, convertendo-a por visão em CPU. A amostragem caiu para 0,23 s no primeiro comparativo. O efeito é pequeno no total ativo e foi verificado com os hashes da atualização. A execução fora da venv CPU poderia ter outro perfil de custo.

A soma amostrada dos working sets do treino consolidado com oito ambientes atingiu 2.303 MiB. A soma dos picos individuais dos quatro processos de avaliação chegou a 1.273 MiB na segunda execução, medida separadamente. O comando completo da segunda execução mediu 145,25 s até a saída, ou 56,40 transições/s, ante 140,35 s no cronômetro da bancada. A amostra de temperatura ficou em 66,0 °C na média e 72,5 °C no pico. O resíduo de IPC é o tempo do passo vetorizado menos o do worker mais lento e inclui cópias, serialização e escalonamento. As médias de CPU ao longo da parede são descritivas, incluem períodos de espera e excluem os processos adicionais de avaliação da amostra principal.

## Perfil físico e observacional

A revisão Performance V1 mantém a otimização da separação espacial, das estatísticas regionais e do encoder. Comparada com Contact Fidelity V1, reduziu de aproximadamente 32,33 para 28,72 ms por decisão no estado de 300 s no piloto anterior. O solver manteve a mesma ordem de pares e a mesma aritmética. Na tentativa desta rodada, pré-empacotar o raio dos candidatos e detectar referências duplicadas uma vez por passo manteve os hashes, mas perdeu tempo em oito das dez medições de física ou do caminho completo e não entrou na revisão. A implementação permanece em Python e conserva o contrato estrutural do JEV. [Bancada da revisão anterior](../../experiments/ppo-foundations/rl-performance-v1/REPORT.md)

O painel de coleta reutiliza 24 estados nas fases 30, 60, 120, 180, 240 e 300 s. O personagem usa HP controlado apenas no painel. Cada configuração executa 1.536 transições e infere ator e crítico na mesma política congelada. O tempo ativo exclui inicialização de processos e hashing.

| Revisão | Ambientes | Transições/s de coleta ativa | Tempo de parede | Pico do conjunto de trabalho | Pico térmico |
|---|---:|---:|---:|---:|---:|
| Contact Fidelity V1 | 8 | 280,58 | 33,51 s | 2.258 MiB | 65,9 °C |
| RL Performance V1 | 8 | 325,61 | 34,10 s | 2.256 MiB | 67,0 °C |
| Consolidada | 4 | 216,91 | 23,52 s | 1.294 MiB | 65,6 °C |
| Consolidada | 6 | 260,75 | 26,54 s | 1.779 MiB | 66,4 °C |
| Consolidada | 8 | 328,61 | 36,85 s | 2.260 MiB | 67,4 °C |
| Consolidada | 12 | 396,49 | 44,65 s | 3.229 MiB | 66,2 °C |

Os hashes por estado coincidiram em todas as linhas. Em oito ambientes, a coleta consolidada foi 1,17× mais rápida que Contact Fidelity V1. Em doze, a coleta ativa ganhou 21% sobre oito, com 43% a mais de memória e maior custo de inicialização. O PPO com 512 transições usa quatro ou oito ambientes para preservar a divisibilidade. Com quatro, mediu 367,11 transições/s ativas e 53,32 de parede. Essa coleta alcançou 136,48 s, ante 68,20 s com oito, e não isola o efeito de recursos. O plano recomenda oito na coleta, quatro na avaliação e um simulador no viewer.

As seis janelas pareadas do replay de F-best usaram seed 1000, HP controlado e encoder v3. Os hashes do estado e dos tensores foram idênticos. O caminho simulação, observação e encoder ficou 1,30× mais rápido pela mediana frente a Contact Fidelity V1. Aos 300 s, a janela teve 173 inimigos e 119 gemas e passou de 12,16 para 9,56 ms por decisão. A carga sintética distinta, aos 300 s, teve 301 inimigos, 160 gemas e mediu 18,23 ms por decisão na consolidada. Nas cargas sintéticas aos 120 s, 512 e 1.024 inimigos levaram 50,85 e 150,65 ms por decisão. Dobrar a população nessas duas cargas compactas elevou de aproximadamente 438 mil para 1,36 milhão os pares examinados em quatro decisões. A compactação e a ocupação da grade importam tanto quanto a população total. [Perfis, tempos por função e hashes](profiling-results.json)

## Treinamento histórico

F completo acumulou 10.219,73 s ativos e 5.303,78 s de avaliação cronometrada. A avaliação correspondeu a 34,17% da soma dos dois cronômetros. A taxa global foi cerca de 193,2 transições/s. O histórico foi de 483,5 no primeiro intervalo a uma mediana ativa de 249,0 nos intervalos encerrados a partir de 2M. O crescimento da duração dos episódios fornece evidência de mudança de exposição, com tempo crescente em ondas densas. A parcela de cada causa da queda permanece indeterminada. Nas janelas calibradas a separação cresceu com a densidade e com a quantidade de pares. Em coletas curtas o forward e backward do PPO também foram relevantes. [Histórico](historical-training.json) · [Estabilidade](../../experiments/ppo-foundations/rl-infrastructure-v2/PPO_STABILITY_REPORT.md)

## Reprodução da bancada

Use as variáveis de [operação](../../experiments/ppo-foundations/rl-infrastructure-v2/TRAINING_PLAN.md), confirme a leitura térmica e execute uma medição por vez. As duas referências usam a bancada do worktree Performance V1 com o respectivo `src`. A comparação PPO preserva rollout 512 e a cadência fixa nas três revisões. Nos testes de 4 e 8 workers, a duração das trajetórias por rollout difere. A série de 6 e 12 workers usa apenas o painel congelado.

```powershell
$base = Join-Path $project 'runs/.worktrees/contact-fidelity-v1'
$performance = Join-Path $project 'runs/.worktrees/rl-performance-v1'
$fRun = Join-Path $fresh 'F-v2g-dr-v1'
$fLatest = Join-Path $fRun 'checkpoints/step-02999808'
$measurements = Join-Path $worktree 'reports/rl-infrastructure-v2'
$common = @('--f-run', $fRun, '--checkpoint', $fLatest, '--hwinfo-csv', $csv, '--max-wall-seconds', '600')
Set-Location $performance
foreach ($item in @(@('contact', $base), @('performance', $performance))) {
    $env:PYTHONPATH = Join-Path $item[1] 'src'
    & $py -B -m scripts.benchmark_rl_performance @common --mode ppo --n-envs 8 --transitions 8192 --evaluation paired --output "$measurements/reproduction-ppo-$($item[0]).json"
    if ($LASTEXITCODE -ne 0) { throw 'A medição da referência foi interrompida.' }
    & $py -B -m scripts.benchmark_rl_performance @common --mode panel --n-envs 8 --window-decisions 16 --repeats 4 --output "$measurements/reproduction-panel-$($item[0]).json"
    if ($LASTEXITCODE -ne 0) { throw 'O painel da referência foi interrompido.' }
}
Set-Location $worktree
$env:PYTHONPATH = Join-Path $worktree 'src'
foreach ($n in @(4, 8)) {
    & $py -B -m scripts.benchmark_rl_performance @common --mode ppo --n-envs $n --transitions 8192 --evaluation paired --eval-workers 4 --require-thermal --output "$measurements/reproduction-ppo-consolidated-$n.json"
    if ($LASTEXITCODE -ne 0) { throw 'A medição PPO foi interrompida.' }
}
foreach ($n in @(4, 6, 8)) {
    & $py -B -m scripts.benchmark_rl_performance @common --mode panel --n-envs $n --window-decisions 16 --repeats 4 --require-thermal --output "$measurements/reproduction-panel-consolidated-$n.json"
    if ($LASTEXITCODE -ne 0) { throw 'O painel foi interrompido.' }
}
```

Para o painel de doze processos, confira a margem térmica e de RAM do painel de oito e acrescente `--n-envs 12 --allow-12` com uma saída nova. O perfil abaixo mede janelas de um replay da política congelada com HP controlado. As alternativas sintéticas de 512 e 1.024 inimigos exercitam a separação em compactação extrema aos 120 s.

```powershell
$scenario = 'config/forest_rl_contact_fidelity_v1.json'
$experiment = 'config/rl_ppo_fresh_v2g_xp050_gamma999.json'
$settings = @('--config', $scenario, '--experiment', $experiment, '--defensive', '--seed', '1000', '--f-run', $fRun, '--hwinfo-csv', $csv, '--require-thermal')
& $py -B -m scripts.profile_rl_performance @settings --decisions 4 --repeats 3 --stress-population 512 --stress-population 1024 --output "$measurements/reproduction-profile-v3.json"
& $py -B -m scripts.profile_rl_performance @settings --source trajectory --replay-checkpoint $source --decisions 12 --repeats 3 --against-src (Join-Path $base 'src') --output "$measurements/reproduction-trajectory-v3.json"
```
