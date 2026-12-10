# Metodologia de validação

## Testes locais

O ambiente de referência da Etapa 5.1 usa **Python 3.12.6**, **Pygame 2.6.1** e **pytest 8.4.2**. O manifesto aceita Python 3.11 ou superior.

Execute a partir da raiz do projeto com o interpretador do ambiente em que o pacote está instalado com o extra `dev`. Nos exemplos, `python` representa esse executável. O `-B` e a opção do pytest evitam arquivos de bytecode e cache. [Instalação](../README.md#instalação-windows)

```powershell
python -B -m pytest -p no:cacheprovider
python -B -m vs_sim.validation movement tests/fixtures/movement_reference_60s.csv
python -B -m vs_sim.cli --seconds 300 --seed 1 --policy circle --json
python -B -m vs_sim.benchmark --episodes 10 --seconds 300
python -B -m vs_sim.benchmark --config config/research_demo.json --episodes 10 --seconds 12
```

A Etapa 5.1 registrou **424 testes aprovados**. O replay de referência tem 3.533 atualizações físicas. Os erros máximo e final devem ficar abaixo de 0,0002 unidade de mundo. [Resultados da Etapa 5.1](ATTRIBUTE_MODEL.md)

Rode a suíte antes e depois de alterações de código. Para uma correção de mecânica, reproduza a falha num caso pequeno e cubra o comportamento esperado em pytest. Os primeiros casos são alvo após período sem inimigos, dano letal no mesmo passo de um ataque ou coleta, tangência, travessia de orbes, passo cruzando uma onda, entradas não finitas e frame de 0 ms. Use configurações controladas para atingir as últimas ondas e testar seus limites.

## Determinismo

Registre a configuração usada, a seed e a sequência ordenada de pares `(ação, dt)`. Reexecute desde `reset(seed)` e compare resultados por passo e snapshots. O snapshot atual é insuficiente para continuar um jogo salvo por omitir partes do estado interno. A equivalência de seeds entre o simulador e o jogo de referência requer evidência sobre seus RNGs.

## Coleta e progressão

Os [testes de progressão](../tests/test_progression.py) cobrem coleta na borda do raio, consumo único de orbes, XP abaixo e exatamente no limiar, avanço de vários níveis em um passo, excedente e reset. Os primeiros limiares são 9, 13 e 17 no cenário legado e 5, 7 e 9 no cenário sintético. `xp` representa o saldo para o próximo nível. O cenário de integração usa a seed 42 e compara snapshots após a morte de um inimigo, sua queda de orbe e a coleta em seguida. Fixtures isolam o spawn e o movimento em memória.

## Comparação com o jogo de referência

Registre plataforma, build, fase, modo, personagem, arma, modificadores opcionais, condições iniciais e política de movimento. Colete observações repetíveis de vídeo ou telemetria disponível. Anote resolução temporal, unidade de medida e limitações de cada observação. Conte objetos por tipo e instante e registre cadência de ataque, contatos, coleta, XP e tempo de sobrevivência conforme o cenário.

Compare no mesmo intervalo simulado. Para eventos aleatórios, compare distribuições de várias execuções. Defina tolerâncias por métrica e justifique-as pela incerteza de medição e pelo objetivo do teste. Registre os resultados antes e depois de cada mudança de mecânica. Percentuais de fidelidade exigem dados empíricos e um critério de cálculo definido.

### Telemetria reproduzível

```powershell
python -m vs_sim.validation telemetry --seed 1
python -m vs_sim.validation telemetry --seed 1 --controlled
```

Cada comando emite JSON com hash da configuração, seed, política circular, passo de 1/60 s, uma amostra por segundo simulado e uma amostra terminal. Cada amostra inclui HP, nível, XP, dano, abates, orbes, spawns acumulados e inimigos vivos por tipo. O JSON também traz o snapshot final. Na execução de referência desta revisão, duas execuções de cada comando produziram JSON byte a byte idêntico. Com HP padrão, a seed 1 terminou aos 70,95 s. Com HP elevado em memória, chegou a 300 s, com pico amostrado de 190 inimigos e 137 abates.

| Medida no início | Telemetria do MVP | Referência pública |
|---|---:|---|
| Inimigos no início da fase Normal | 0 | 10 spawns iniciais na [ficha de Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest) |
| XP necessário do nível 1 ao 2 | 9 | 5 XP na [ficha de progressão](https://vampire.survivors.wiki/w/Level_up) |

Essa bancada inicial comparou dois pontos documentados e registrou a necessidade de séries observadas em condições equivalentes para comparar trajetórias de 300 s. A carga com HP elevado serve para desempenho e cobertura temporal. Consulte as medições posteriores nos relatórios do perfil correspondente.

## Desempenho headless

Registre hardware, versão de Python, configuração, seed ou intervalo de seeds, `dt`, política, passos, segundos simulados, tempo de parede e motivo de encerramento. Compare execuções com a mesma carga. Use tempo por passo, passos por segundo e pico de objetos ativos para localizar regressões. Métricas de renderização como FPS usam o visualizador.

Identifique o benchmark com parâmetros padrão e o cenário controlado que força cobertura de 300 s. O benchmark padrão termina em caso de morte do jogador. Uma rodada com HP aumentado em memória serve para verificar as últimas ondas e deve registrar essa diferença.

### Linha de base histórica do MVP

A primeira suíte registrou seis testes aprovados em 0,23 s. Com as seeds 1–10, política circular e `dt = 1/60 s`, o benchmark inicial executou 39.345 passos e 655,750 s simulados em 1,231 s de parede, ou 532,8× o tempo real. As partidas duraram de 52,82 s a 81,58 s e alcançaram no máximo a segunda onda.

No cenário controlado com HP elevado, duas execuções com seed 1 chegaram a 300 s em 18.000 passos, com igualdade dos resultados por passo e dos snapshots finais. [Perfil MVP](../config/waves_0_5min.json)

Na modularização do combate, a comparação controlada usou a seed 1, HP elevado, política circular e `dt = 1/60 s`. O MVP completou os mesmos 18.000 passos com resultados por passo e snapshot final idênticos antes e depois. Em duas execuções intercaladas por versão, o intervalo foi de 227,7–266,9× o tempo real antes e 226,2–249,9× depois. O cenário sintético de 12 s é uma carga complementar para medir a arma direcional e os comportamentos configuráveis.

### Benchmark e profiling de 300 s

```powershell
python -m vs_sim.validation benchmark --seed 1 --episodes 3
python -m cProfile -o simulation.prof -m vs_sim.validation benchmark --seed 1 --episodes 1
python -m pstats simulation.prof
```

No `pstats`, use `sort time` e `stats 14` para listar os maiores tempos próprios. No perfil da seed 1, `_update_enemies` consumiu 2,55 s de tempo próprio em 5,02 s perfilados, e `_collect_orbs` consumiu 0,46 s. O benchmark sem profiler completou 54.000 passos e 900 s simulados, com seeds 1–3, Python 3.12.6 e Ryzen 5 5600. A medição foi de 3,82 s de parede (235,5× o tempo real).

### Instalação por wheel

Em um ambiente com as dependências de build disponíveis, gere a wheel com `python -m pip wheel --no-deps --wheel-dir dist .`. Instale-a em um ambiente virtual limpo com `python -m pip install --no-deps <arquivo.whl>`. Em outra pasta, execute `python -I -m vs_sim.cli --seconds 1 --json` e confirme que a configuração tem duração de 300 s e cinco ondas via `vs_sim.load_config()`.

O teste desta revisão reproduziu `FileNotFoundError` na wheel anterior. A wheel com o recurso em `vs_sim/data/` carregou a configuração e executou a CLI em um ambiente limpo, fora do checkout. O JSON no pacote é idêntico ao JSON de `config/`. Ao editar a configuração padrão, sincronize a cópia empacotada. A suíte verifica essa igualdade.

### Revisão de passos longos

Dois casos em `tests/test_sim.py` reproduzem a dívida de cooldown com um alvo fora do alcance e a dívida de spawn com teto parcialmente disponível. A arma descarta o atraso quando a tentativa fica sem alvo válido. O orçamento mantém menos de uma unidade quando o teto bloqueia parte ou toda a cota, seguindo o limite já usado para o teto cheio.

Para avaliar subpassos, foram comparadas duas execuções com seed 1 e HP inicial de 1.000.000 em memória. Em ambas, 60 ações cardinais ciclaram por +X, +Y, −X e −Y, cada uma mantida por 5 s. No primeiro caso, cada ação gerou uma chamada de 5 s. No segundo, gerou 300 chamadas de 1/60 s.

| Chamadas em 300 s | Tempo de parede | Spawns | Abates | Dano nominal |
|---|---:|---:|---:|---:|
| 60 | 0,019 s | 353 | 165 | 520 |
| 18.000 | 1,286 s | 314 | 124 | 344 |

Subdividir passos longos muda quando movimento, spawn, contato e ataque são avaliados. O experimento com chamadas públicas inclui o custo do adaptador de cada chamada e serve como aproximação, não como medição de uma implementação interna. Mantivemos o comportamento público de `step(ação, dt)`, incluindo a divisão nas fronteiras das ondas. Para experimentos comparáveis, continue usando chamadas de 1/60 s. Uma futura adoção interna deve definir resíduos, fronteiras de onda e parada por morte, além de medir equivalência e custo com uma carga de referência.

### Equivalência de lotes fixos

O [protótipo de testes](../tests/test_fixed_time.py) agrupa chamadas de 1/60 s sem mudar o motor. Em uma carga de 300 s com seed 1 e HP elevado em memória, 600 ações cardinais alternadas foram mantidas por 30 ticks cada. As 18.000 chamadas individuais levaram 1,070 s e as chamadas agrupadas pelo protótipo levaram 1,106 s. Os snapshots finais e o estado do RNG foram iguais. Essa medição inclui o laço Python e a verificação de terminal do protótipo.

| Carga | Antes | Depois | Passos em ambas as rodadas |
|---|---:|---:|---:|
| Padrão, 10 episódios | 735,8× | 674,0× | 41.267 |
| Sintética, 10 episódios | 1.454,4× | 1.245,2× | 7.200 |
| Controlada, três episódios de 300 s | 260,5× | 241,7× | 54.000 |

Os benchmarks padrão e sintético usam seeds 1–10. A carga controlada usa seeds 1–3. As medições antes e depois são rodadas distintas sobre o mesmo código de produção. A tabela registra a variação observada entre as rodadas.

## Perfil de referência de 60 s

Resultados, fontes, aproximações e comandos em [REFERENCE_PROFILE.md](../experiments/calibration/REFERENCE_PROFILE.md). O teste de equivalência do perfil também detectou e corrigiu um arredondamento no fim de 3600 ticks.
