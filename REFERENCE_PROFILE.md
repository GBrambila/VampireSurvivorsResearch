# Perfil jogável de referência — Mad Forest, primeiro minuto

Implementação independente, com código e arte geométrica próprios. O perfil
`config/mad_forest_reference.json` é um cenário de regressão do visualizador.
A versão instalada do jogo pelo usuário permanece desconhecida.
O recorte termina aos 60 s, antes do chefe e da onda iniciados em 01:00.
Os cenários `waves_0_5min.json`, `research_demo.json` e `calibration_demo.json`
continuam disponíveis; o padrão headless foi mantido por compatibilidade.

## Evidência documental

| Parâmetro | Valor | Fonte |
|---|---|---|
| HP, armadura | 120, +1 | [Antonio](https://vampire.survivors.wiki/w/Antonio_Belpaese) |
| Might | +10% a cada 10 níveis, máximo +50% | [Antonio](https://vampire.survivors.wiki/w/Antonio_Belpaese) |
| Whip nível 1 | horizontal em área, dano 10, cooldown 1,35 s, amount 1 | [Whip](https://vampire.survivors.wiki/w/Whip) |
| População inicial | 10 (Normal) | [Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest) |
| Onda 00:00 | Red-Eyed Pipeestrello 2 (BAT3), mínimo 15, intervalo 1 s | [Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest), [tabela alternativa](https://vampire-survivors.fandom.com/wiki/Mad_Forest) |
| BAT3 | HP 5, Power 5, XP 1 | [Pipeestrello](https://vampire.survivors.wiki/w/Pipeestrello) |
| XP inicial | 5 e 15 XP por subida | [Level up](https://vampire.survivors.wiki/w/Level_up) (referência já registrada em GAME_SPEC.md) |

As fontes documentais não são medições próprias. A ficha de BAT3 informa
MSpeed 140, e a fase tem multiplicadores de movimento; a conversão para as
unidades do motor não está determinada. Não se aplicou diretamente o 140.

## Aproximações configuráveis (não são valores oficiais)

| Campo | Valor | Justificativa |
|---|---:|---|
| Velocidade do jogador e morcego | 120, 70 unidades/s | Manter ordem de grandeza do MVP e permitir manobra; medir razão de velocidades real. |
| Raios do jogador, morcego e coleta | 10, 8, 28 | Hitboxes simplificadas coerentes com escala do motor, não medidas. |
| Chicote, comprimento e largura | 104 × 44 | Retângulo instantâneo frontal, teste pelo centro; permite comparar visualmente e ajustar. |
| Primeira ativação | primeiro tick | Hipótese; disparos ciclam inclusive sem alvos. |
| Janela visual | 0,15 s | Apenas renderização; não é duração física do acerto. |
| Spawn inicial | raio 70–160 | Dez morcegos visíveis, distâncias aleatórias; não foi medido. |
| Spawn de reposição | raio 390–430 | Fora do viewport padrão (640 × 360 unidades), distribuição radial provisória. |
| Reposição | completar até 15 a cada 1 s | Interpretação do mínimo e intervalo documentados, não confirmada por telemetria. |
| Teto de segurança | 190 | Limite de engenharia herdado do MVP; não corresponde ao mínimo da wiki. |
| Cooldown de contato por inimigo e invulnerabilidade global | 0,55 s e 0,5 s | Hipóteses para evitar dano simultâneo de todos os inimigos. Invulnerabilidade após dano existe, mas duração aqui não foi medida. |
| Piso de dano | 1 | Hipótese de mitigação. |
| XP a partir do nível 3 | 5 + 5 × nível | Fallback provisório, não curva original. |

O perfil não implementa as escolhas de melhoria, outros equipamentos, níveis
individuais do Whip, knockback, atração de gemas, obstáculos, fontes luminosas,
despawn, separação entre inimigos, chefes, enxames ou ondas 01:00–05:00.
A arma permanece no nível 1, mesmo quando o jogador sobe de nível.
O campo `damage_taken` permanece nominal, não mede HP efetivamente perdido.
Use ticks de 1/60 s; passos grandes mantêm a semântica legada, não são equivalentes.

## Execução

No PyCharm, execute o módulo `vs_sim.viewer` com
`--config config/mad_forest_reference.json`. WASD/setas, R reinicia a mesma
seed e Esc fecha. Os desenhos não reutilizam sprites comerciais.

```powershell
& '..\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/mad_forest_reference.json
& '..\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/calibration_demo.json
& '..\.venv\Scripts\python.exe' -m vs_sim.cli --config config/mad_forest_reference.json --seed 1 --seconds 60 --policy circle --json
& '..\.venv\Scripts\python.exe' -m vs_sim.benchmark --config config/mad_forest_reference.json --episodes 10 --seconds 60
& '..\.venv\Scripts\python.exe' -m pytest
```

## Validação desta alteração

Ambiente Linux, Python 3.13.5, pytest 9.0.2. 150 testes passaram, 3 foram
ignorados por Pygame indisponível. Não houve validação visual real nem teste no
Windows. Dez episódios circulares: 36.000 ticks, 600 s simulados, 0,369 s de
parede (1624,9×), carga leve do primeiro minuto, não comparar diretamente com
os benchmarks de cinco minutos ou com outro computador. Seed 1: parado morreu
aos 15,283 s, com 14 abates; política circular completou 60 s com 112 HP e 1 abate.
Esses resultados caracterizam o modelo, não comprovam fidelidade.

## Próximo marco

Jogar o mesmo minuto no original e neste perfil; registrar vídeo da versão
real, medir escala, geometria e intervalo dos golpes, velocidade relativa,
mitigação e separação das entidades. Calibrar primeiro esses dados, depois
introduzir níveis do Whip, escolhas de upgrade e ondas seguintes com seus
chefes/enxames. Não voltar a substituir o ataque principal por um proxy genérico.
