# Etapa 4 — Experiência e equipamentos

Na raiz do projeto, execute o perfil de 315 s com progressão.

```powershell
& '..\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_progression_315s.json --dev
```

Escolha melhorias clicando no cartão ou pressionando a tecla indicada
de **1** a **9**. No modo de desenvolvimento, **F9** concede 5 XP,
**F11** alterna a seleção automática e **F10** exporta o relatório.

## Referências e aproximações

| Parâmetro | Valor | Classificação |
|---|---|---|
| XP cumulativo para o nível L | 5 × (L − 1)² | Relação experimental fornecida |
| BlueGem, GreenGem e RedGem | Azul com 1 ou 2 XP, verde com 3 XP e vermelho acumulado com valores observados de 26, 27 e 44 XP | Observações fornecidas. A aparência e o XP são campos independentes |
| Limites | 400 gemas totais, 200 gemas de sangue | Referências internas fornecidas. O modelo conta gemas de sangue também no teto geral |
| Raios de Character01 | 0,09 no corpo e 0,30 no ímã | Calibração aprovada, em unidades de mundo |
| Raio da gema | 0,025 unidade de mundo | Provisório |
| Região magnética | Raio do ímã × 1,0 | Limiar provisório para o centro da gema |
| Atração | 2 unidades de mundo/s², até 1,8 unidade de mundo/s | Provisória. Após a ativação, a gema acelera a partir do repouso em direção ao jogador |
| Índice espacial | Células de 0,30 unidade de mundo | Parâmetro de implementação |

A tabela provisória `progression.gems.drops` atribui 1 XP a cada tipo
voador e ao enxame, 2 XP a GroundEnemy01 e GroundEnemy02, e 3 XP aos
demais tipos cadastrados. O fallback concede 1 XP. O perfil de
referência deixa BloodGem disponível para configuração de drops.
Os tipos cadastrados usam as aparências azul e verde e a consolidação
também pode produzir vermelho. Remoções espaciais continuam registradas
separadamente das mortes que geram gemas.

Ao atingir um teto, o drop é somado à gema elegível mais próxima, com
empate pelo menor ID. O teto de sangue direciona o acúmulo a uma gema de
sangue. `oldest` usa a gema elegível mais antiga. A posição e o estado
de atração da gema que recebe o XP são preservados. Essa política é
provisória e conserva o XP disponível.

A entrada na região magnética marca a gema como atraída. O
deslocamento começa na atualização física seguinte e a coleta ocorre
quando os círculos da gema e do jogador se intersectam. A consulta de
gemas em repouso usa o grid e o segmento percorrido pelo jogador. Gemas
já atraídas são atualizadas separadamente. `xp_generated = xp_available
+ xp_collected` registra o balanço dos drops.

## Equipamentos e oferta

| Equipamento | Categoria | Alterações por nível |
|---|---|---|
| HorizontalSlash | Ativo | Nível 1 com o comportamento aprovado. Níveis 2–4 com dano ×1,15, ×1,30 e ×1,45. Nível 4 usa intervalo ×0,95 |
| DamageCharm | Passivo | Níveis 1–3 com dano ×1,08, ×1,16 e ×1,24 |
| CooldownCharm | Passivo | Níveis 1–3 com intervalo ×0,95, ×0,90 e ×0,85 |

Os multiplicadores acima do nível inicial e os dois passivos são
provisórios. Cada linha de nível usa um multiplicador sobre a base. Os
multiplicadores dos equipamentos se combinam por produto. Ataques
existentes mantêm o dano e o nível de criação e o próximo disparo
já agendado mantém o horário.

HomingProjectile, DirectionalProjectile, DamageAura e
PersistentDamageZone estão cadastrados como extensões indisponíveis.
A oferta escolhe até três opções elegíveis uniformemente, sem
reposição, com RNG derivado da seed em fluxo próprio. São considerados
requisitos, o teto de um ativo e dois passivos e o nível máximo
configurado. Quando as opções elegíveis acabam, os níveis correspondentes
ao XP acumulado são reconhecidos automaticamente.

## API headless

`Simulation.pending_upgrades` expõe a oferta atual.
`Simulation.choose_upgrade(equipment_id)` valida e aplica a escolha,
sem consumir tempo. O subpasso que coleta o XP termina normalmente.
Chamadas posteriores a `step` devolvem o estado corrente até que
todas as escolhas pendentes tenham sido resolvidas. O adaptador
`SimulationEnv` expõe as mesmas operações para um agente.

A política automática escolhe a primeira oferta e é usada pela CLI e
pelos benchmarks. O relatório de desenvolvimento registra balanço de XP,
XP de F9, consolidações, níveis, ofertas, escolhas e inventário.

```powershell
& '..\.venv\Scripts\python.exe' -m pytest
& '..\.venv\Scripts\python.exe' -m vs_sim.validation benchmark --config config/forest_progression_315s.json --seed 1 --episodes 1
```

Na carga controlada com seed 1, a política automática completou 315 s em
18.900 passos. A sessão chegou ao nível 8 com sete escolhas, 793 XP
gerados, 267 coletados e 526 disponíveis. A medição de parede foi
39,98 s, com 2,12 ms por passo e 7,88× o tempo real.
