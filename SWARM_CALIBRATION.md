# Calibração das hordas SwarmEnemy01

Os registros do JEV confirmam três formações de 50 morcegos aos 125, 130 e 135 s. Em 10 das 11 partidas que registraram essas hordas, duas formações vivas apareceram juntas na câmera em pelo menos uma amostra. A correção mantém a programação e calibra a geometria, as direções individuais e o tempo de vida. No replay do checkpoint anterior com seed 2001, a contagem visível aos 130,98 s passou de 89 morcegos em duas hordas para 8 em uma horda. As duas formações continuavam ativas no mundo.

## Fontes e critério de medição

Foram cruzadas 28 partidas com `entities.jsonl`, `events.jsonl` e `input-replay.jsonl` do JEV, incluindo cópias `.gz`. A captura mais recente é a `20261127-072721-5891732be58746519600de0510a9e992-r000001`, da DLL 0.18.3 em Windows. As partidas com formações trazem Mad Forest (`stage_type=0`), Antonio (`character_type=1`), multiplicador nominal de velocidade da fase 1 e `_targetTick=1`. Equipamentos e entradas variam. O esquema 1 dos arquivos detalhados não carimba o build do jogo por partida. [Validação do JEV v2](C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/recordings/observation-v2-validation-live-20261127T042711.md)

- A unidade de tempo é o segundo do relógio ativo da fase. Cada retorno de `Stage.SpawnEnemyUnit` com `enemy_type=6` foi ligado ao replay pela partida e `unity_frame`. A identidade no gravador foi cruzada com `stageEventId` nos snapshots. Os 1.600 retornos encontrados no recorte de 315 s tiveram identidade associada. A geração de cada grupo ocorreu no mesmo frame Unity. Os horários da tabela têm resolução de frame.
- O primeiro snapshot e a primeira presença em tela são medições separadas. A primeira detecção sucedeu a geração em 0 a 0,100 s, com mediana de 0,050 s. Usei o centro reportado pelo inimigo e a projeção ortográfica da amostra para contabilizar centros vivos na câmera de 8,10 × 4,56 u. Intervalos entre primeira e última amostra visível podem conter lacunas. Uma gravação tem uma linha de entidades truncada no fim, após a janela de 145 s.
- A posição de geração foi medida a partir do jogador antes da física, quando registrada no replay. A posição após a física foi usada nos demais frames. As posições e vetores do JEV têm +Y para cima. A configuração do simulador reflete esse eixo. As estimativas usam a lista detalhada do estágio, que também contém inimigos fora da câmera. [Contrato de gravação experimental](C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/contracts/experimental-recording.md)

## Programação e passagem pela câmera

| Evento nativo | Geração observada | Formações | Morcegos por formação |
| ---: | --- | ---: | ---: |
| 1 | 125,001–125,018 s | 11 | 50 |
| 2 | 130,001–130,018 s | 11 | 50 |
| 3 | 135,001–135,051 s | 9 | 50 |
| 4 | 245,002 s | 1 | 50 |

Os intervalos medidos entre os eventos 1–3 foram de 5,000 a 5,033 s. Uma nova horda nasceu enquanto a anterior seguia ativa ou visível em várias partidas. O pico foi de 100 morcegos ativos e 76 visíveis em amostras com sobreposição. A primeira presença visível variou de 0 a 0,700 s depois da geração e a janela entre primeira e última presença visível, de 0,833 a 9,733 s, com mediana de 5,267 s. Na partida `20261127-010144-…-r000001`, o primeiro grupo saiu da câmera antes de o segundo entrar. A captura v2 mais recente registrou sobreposição.

| Grupo na captura v2 de 27/11 | Geração | Primeiro snapshot | Primeiro–último centro visível |
| --- | ---: | ---: | ---: |
| 1 | 125,001 s | 125,034 s | 125,034–131,235 s |
| 2 | 130,001 s | 130,018 s | 130,701–136,501 s |
| 3 | 135,018 s | 135,068 s | 135,401–139,785 s |

A câmera acompanha o jogador. O deslocamento no rumo da formação pode prolongar a janela visível. Deslocamentos em sentido contrário ou transversais podem encurtá-la. Os inputs incluem, por exemplo, repouso na geração do primeiro grupo e `A` na geração do segundo e do terceiro da captura v2. A programação persistiu sob sequências de movimento diferentes. A janela do jogador parado no simulador e as janelas em movimento foram verificadas separadamente.

O grupo de 245 s apareceu na gravação `20261125-224131-866f3382c979449dad7e960df9a6dff5` e ficou visível entre 245,469 e 249,719 s. Em outras quatro partidas que passaram de 255 s, a varredura de entidades e os retornos diretos não mostraram o grupo. O simulador conserva esse evento no cenário. Sua condição de disparo no jogo permanece indeterminada. [Gravação de 25/11](<C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261125-224131-866f3382c979449dad7e960df9a6dff5>)

## Formação, velocidade e saída

- Os 1.600 centros de geração ajustam-se a uma elipse centrada no jogador, com raios de 5,2524 e 3,2828 u. Cada formação ocupa uma seção de 17,617° a 17,668°, com mediana de 17,641°. A extensão medida da formação foi de 0,066 a 1,552 u em X e de 0,269 a 1,007 u em Y, conforme a orientação. O modelo anterior usava uma malha lateral de 0,96 × 2,34 u com 50 rumos paralelos.
- Os vetores não nulos do controlador no início das trajetórias confirmam a velocidade nominal de **1,7787 u/s**. Em cada grupo, o erro angular mediano entre os vetores e o rumo de cada morcego até o ponto de geração do jogador ficou entre 0,63° e 1,91°. O novo modelo fixa esse rumo individual na emissão. A aproximação preserva a separação física do motor e dispensa hipóteses de perseguição contínua.
- Dos 871 despawns sem golpe letal registrado, 813 morcegos já estavam fora do retângulo comum na última amostra viva. Para 822 desses morcegos, a transição observada para morto ocorreu entre 10,000 e 10,117 s de idade, mediana de 10,033 s. O `Despawn` confirmado teve mediana de 10,117 s e máximo de 10,850 s. Os 49 casos precoces restantes apareceram numa morte simultânea de 92 inimigos em 126,101 s, após a escolha da arma 24. O JEV registrou a associação temporal com o Pentagrama. Essa ocorrência ficou fora da estimativa de expiração da formação. [Análise de mortes do JEV](C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/contracts/match-research.md)

O perfil de atributos configura uma elipse de **10,505 × 6,566 u**, uma seção de **18°** com 50 pontos espaçados de 0,36° e sorteio pelo RNG da instância entre os 32 ângulos centrais observados, arredondados a 0,1°. Essa distribuição é empírica. Aos **10 s ativos** de vida, os sobreviventes são removidos pelo agendador, inclusive quando o passo cruza esse prazo. A contagem de expirações fica em remoções. A câmera e o retângulo comum mantêm suas dimensões. O tipo conserva HP, poder de contato, velocidade nominal e regras de combate.

## Comparação no simulador

As 15 cargas isoladas cruzaram as seeds 1, 19 e 41 com repouso, leste, oeste, norte e nordeste. Foram 22 s por cenário, a 60 Hz, com a separação de inimigos em funcionamento, sem outras ondas ou dano de arma. O HP elevado em memória permitiu completar as passagens. O critério de câmera é o mesmo do JEV.

| Medida nos 15 cenários | Malha anterior | Arco calibrado |
| --- | ---: | ---: |
| Cenários com sobreposição visível | 8 | 8 |
| Sobreposição total por cenário, mediana | 0,18 s | 0,08 s |
| Sobreposição total por cenário, maior valor | 10,43 s | 4,98 s |
| Máximo de formações visíveis juntas | 3 | 2 |
| Máximo de morcegos visíveis | 141 | 100 |

O replay por inferência do checkpoint `step-00105472`, nas cinco seeds de desenvolvimento 2001–2005, manteve o horizonte de 180 s e as ações de 15 Hz. Na seed 2001, a amostra aos 130,98 s tinha 39 + 50 morcegos visíveis antes da calibração. Com o novo perfil, havia 46 + 50 ativos e somente 8 visíveis. Na seed 2003, a calibração aumentou a sobreposição aos 131 s. O efeito depende da trajetória e dos ângulos sorteados. As seeds mantêm o determinismo dentro de cada perfil. Esses resultados medem a mudança no cenário com os mesmos pesos.

### Desempenho e regressões

O benchmark headless de RL usou política circular, seeds 2001–2002, HP controlado e `dt=1/60 s`. Os dois perfis atingiram as seis ondas, com 37.800 ticks e 630 s simulados no total. Com observação e encoder, o tempo de parede passou de 30,19 s para 31,91 s (+5,7%). A vazão medida foi de 1.252 para 1.185 ticks/s e de 313 para 296 decisões/s. O tempo de física e métricas cresceu de 15,62 s para 17,34 s nessa carga. Os morcegos podem continuar ativos e participar da simulação depois de sair da câmera.

Com o motor final e sem observação ou encoder, dois pares alternados compararam a configuração antiga com a calibrada na mesma carga. A média foi de 16,04 s para a malha e 17,33 s para o arco (+8,0%). Esse par mede o custo do cenário para a mesma política, incluindo as mudanças na população e nas trajetórias.

A suíte passou com **497 testes**, ante 484 na linha de base. Os testes verificam o arco, o rumo individual, a duração, a sequência de entrada e saída em diferentes direções, a presença além do retângulo, a expiração no prazo mesmo em passos longos e a conservação da antiga configuração em checkpoints. A comparação entre os perfis de atributos e multiarmas continua exigindo igualdade fora das diferenças de progressão e de formação calibrada. O replay de movimento manteve erro máximo de 0,00008281 u, abaixo do limite de 0,0002 u. Com SDL dummy, o visualizador reproduziu a amostra de 130,98 s com os dois perfis e conferiu as contagens de 89 e 8. Os hashes de 24 arquivos de resultados e checkpoints dos experimentos anteriores permaneceram iguais.

## Reprodução e lacunas

O visualizador manual usa `forest_attributes_315s.json` por padrão. `forest_rl_315s.json` herda a mesma calibração. Os checkpoints anteriores conservam o cenário embutido para reprodução histórica. Para assistir aos mesmos pesos no cenário corrigido, use a configuração explícita.

```powershell
$py = '.\.venv\Scripts\python.exe'
$checkpoint = 'runs/rl-180s/checkpoints/step-00105472'
& $py -m vs_sim.viewer --checkpoint $checkpoint --seed 2001 --playback-config config/forest_rl_315s.json
```

A medição do JEV é reproduzível com o módulo de análise offline. Os agregados e o comparativo ficam em `reports/swarm-calibration-jev.json` e `reports/swarm-sim-comparison.json`. As medições headless estão em `reports/swarm-benchmark-*.json`.

```powershell
$jevRecords = 'C:\Program Files (x86)\Steam\steamapps\common\Vampire Survivors\BepInEx\recordings'
& $py -m vs_sim.swarm_calibration $jevRecords | Set-Content -Encoding UTF8 reports/swarm-calibration-jev.json
& $py -B reports/swarm-sim-comparison.py
```

Para resolver a ausência intermitente do evento 4, uma coleta futura precisa do agendamento, das tentativas e do resultado do disparo no gerenciador de eventos, incluindo `StageEventId`, o relógio ativo, a condição avaliada, o resultado do sorteio quando houver e a configuração de fase. Para confirmar a distribuição dos ângulos e a relação com os inputs, registre o ângulo sorteado, o alvo inicial, o centro da câmera e o movimento do jogador no frame de geração de mais formações. Para distinguir expiração, animação de morte e descarte por distância, registre o motivo, o estado e as posições imediatamente antes de remover cada inimigo, além do build e dos modos da fase por partida.
