# Roadmap de fidelidade

Este documento acompanha as hipóteses e medições de comportamento. O [roadmap de infraestrutura](ROADMAP.md) acompanha a API, os testes, o desempenho e a integração futura.

## Atualização: perfil jogável do primeiro minuto

O visualizador agora abre `config/mad_forest_reference.json`, que utiliza
Antonio/Whip e a composição documentada da primeira onda. Veja
[REFERENCE_PROFILE.md](../experiments/calibration/REFERENCE_PROFILE.md) para valores, hipóteses,
testes e limitações. O perfil está implementado, mas não calibrado contra
uma partida real. A configuração headless legada continua como referência de
regressão. A seguir: comparar movimento, golpes e contatos com o jogo real,
implementar progressão de armas e expandir para as ondas seguintes.

## Linha de base histórica

A configuração padrão [waves_0_5min.json](../config/waves_0_5min.json) usa a arma provisória `nearest_target_proxy`, que seleciona um alvo por proximidade. O ataque direcional em retângulo está ativado no cenário sintético [research_demo.json](../config/research_demo.json). Ambos são modelos de pesquisa. O retângulo instantâneo e a seleção pelo centro dos inimigos são aproximações do simulador.

## Próximo recorte

1. **Personagem.** Fixar versão, plataforma, modo e modificadores da sessão de referência descrita em [GAME_SPEC.md](GAME_SPEC.md). Conferir os atributos iniciais documentados e medir separadamente deslocamento em unidades observáveis, mudança de orientação e dano efetivo no primeiro contato. Em cenários próprios de teste, validar as regras genéricas de atributos e mitigação com entradas controladas.
2. **Ataque horizontal.** Medir o tempo da primeira ativação, a cadência, o lado do ataque ao se mover ou parar, a região de acerto e a possibilidade de atingir vários alvos. Validar geometria, ordem dos impactos e repetição de acerto em cenários originais com alvos posicionados de forma conhecida. A implementação direcional existente permite experimentar essas hipóteses, com geometria e cadência a confirmar.
3. **Primeira onda.** Registrar separadamente a população no início, os spawns subsequentes e a população viva ao longo da primeira janela do relógio, com amostras perto da transição. Distinguir quantidade mínima esperada, teto de vivos e quantidade observada. Registrar identificadores de variantes apenas quando a evidência permitir. Validar regras configuráveis de população inicial e reposição em uma onda original controlada.

## Auditoria dos primeiros 60 segundos

| Aspecto | Documentação de referência | Observação no MVP |
|---|---|---|
| Atributos iniciais | A ficha do personagem registra 120 HP e +1 de armadura. [Ficha do personagem](https://vampire.survivors.wiki/w/Antonio_Belpaese) | 100 HP no início. O modelo padrão aplica dano nominal de contato sem regra de armadura. |
| Ataque | A ficha registra ataque horizontal, dano base 10 e cooldown base de 1,35 s. [Ficha da arma](https://vampire.survivors.wiki/w/Whip) | O seletor padrão atingiu apenas o mais próximo de dois alvos imóveis. Os golpes foram registrados em aproximadamente 0,016667, 1, 2 e 3 s. |
| População inicial | A ficha do modo Normal registra dez spawns iniciais. [Ficha da fase](https://vampire.survivors.wiki/w/Mad_Forest) | A seed 1 iniciou com zero inimigos. No tick 3.600, imediatamente antes de 60 s no relógio de ponto flutuante, o MVP tinha 108 spawns acumulados, 55 vivos e 53 abates. |

As medições acima são do simulador. Reproduza a primeira janela com seed 1, HP padrão, política circular e `dt = 1/60 s` usando a telemetria descrita em [VALIDATION.md](VALIDATION.md). O cenário sintético continua sendo usado para regressão da geometria direcional e como benchmark separado.

### Experimentos para os dados desconhecidos

- **Personagem:** em uma sessão de referência com a versão registrada e sem modificadores opcionais, capture um trecho de movimento horizontal e um contato isolado. Registre deslocamento em pixels por quadro com a escala da câmera e a diferença de HP. A conversão para unidades do simulador e o efeito da armadura sobre o dano observado seguem pendentes.
- **Ataque horizontal:** capture a partir da entrada na fase, registre a última direção e marque os quadros da primeira ativação e dos impactos subsequentes. Repita com alvos à frente, atrás e perto das bordas. Registre intervalos entre ativações, largura, alcance e janela de acerto como desconhecidos até haver medições com resolução temporal e espacial identificadas. O cooldown base documentado, sozinho, não determina o instante do primeiro golpe.
- **Primeira onda:** registre a população assim que o controle for liberado, conte surgimentos e abates separadamente e marque quadros imediatamente antes e depois de 60 s. Repita com o mesmo protocolo de movimento e conserve registros de alvos fora de quadro como dados censurados. Quantidade inicial documentada, população mínima de onda e taxa efetiva de reposição são medidas distintas.

O próximo marco verifica o primeiro ataque e a primeira onda com evidência reproduzível. A expansão para outras armas e o treinamento ficam fora desse marco.

## Bancada funcional de calibração

O cenário independente [calibration_demo.json](../config/calibration_demo.json) exercita redução de dano, ataque horizontal, curva de XP e reposição durante 60 s. Os limiares 5 e 15 de XP para os dois primeiros avanços vêm da [ficha de progressão](https://vampire.survivors.wiki/w/Level_up). HP, armadura, piso de dano, dimensões do ataque, cadência, contagens e intervalos do cenário são controles sintéticos. Depois dos dois limiares documentados, o cenário volta à fórmula configurável do MVP para continuar os testes.

- **Armadura:** neste modelo, o HP perde o dano nominal menos a armadura, limitado pelo piso configurado e pelo dano nominal. O campo `damage_taken` mantém a soma nominal. Para verificar a fórmula externa, registre o mesmo inimigo e variante em contatos isolados com e sem armadura opcional, incluindo um golpe de baixo dano. Identifique o HP antes e depois e descarte contatos simultâneos.
- **Ataque horizontal:** a implementação usa o último sentido de movimento em X e um retângulo instantâneo que considera o centro do inimigo. Para medir outro modelo, capture a primeira ativação, sucessivas ativações, alternância de direção, movimento estritamente vertical e alvos dentro e fora dos limites. Anote quadro de efeito, quadro de dano, escala da câmera e posição relativa de cada alvo. A área, o atraso inicial e a janela efetiva da referência continuam desconhecidos.
- **Ondas:** `spawn.initial_count` usa o mix da primeira onda no reset. `min_alive` e `refill_interval` verificam a população em intervalos relativos ao começo da onda. Uma atualização longa que cruza vários intervalos faz uma reposição, sujeita ao teto global. Para obter uma série comparável, registre população inicial, novos spawns, mortes e saídas de quadro em rodadas equivalentes, sobretudo ao redor de 60 s. Filmar apenas os inimigos visíveis não determina o total fora da tela.

Use `python -m vs_sim.cli --config config/calibration_demo.json --seconds 60 --seed 1` para reproduzir o cenário. Os testes isolados exercitam situações de contato e de acerto que podem não ocorrer numa trajetória circular específica.

A bancada pode ser aberta com `python -m vs_sim.viewer --config config/calibration_demo.json`. O retângulo dourado marca a posição e o lado de cada ativação do ataque horizontal, inclusive tentativas que erram. O destaque de 0,15 s facilita a leitura e tem finalidade visual. A área continua sendo resolvida instantaneamente. Para abrir o antigo padrão, use `--config config/waves_0_5min.json`.

## Evidência e aceitação

- Para cada observação, registre fonte ou captura, versão, plataforma, condições iniciais, unidade, método, resolução temporal e incerteza. Separe dados documentados, medidas diretas e hipóteses. Registre valores desconhecidos como pendentes.
- Para medições de combate, registre a trajetória de entrada, o quadro ou instante observado e o critério que define início, impacto ou spawn. Compare várias repetições quando houver aleatoriedade.
- Cada ordem de eventos ou parâmetro novo requer uma verificação reproduzível no simulador. Mantenha a configuração padrão provisória até haver evidência suficiente para uma mudança. Use [VALIDATION.md](VALIDATION.md) para registrar replays, tolerâncias e benchmarks.
- A fidelidade das trajetórias completas segue pendente de séries observadas sob condições equivalentes. Treinamento e recompensas ficam fora deste roadmap.
