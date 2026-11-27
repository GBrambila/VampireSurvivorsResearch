# Calibração espacial — Mad Forest Normal

O visualizador do cenário de referência inclui um marcador diagnóstico fixo chamado Mercador. Não é uma loja funcional e não altera a simulação de combate, os inimigos, o RNG ou a movimentação.

## Proveniência

- Direção leste (direita), próximo ao ponto inicial: [Prima Games, guia de 1/6/2022](https://primagames.com/tips/vampire-survivors-merchant-guide-location-items-and-more). A referência é de uma versão antiga; verificar na versão instalada.
- O mercador nas fases normais depende de desbloquear Glass Vizard. [Wiki, relics](https://vampire.survivors.wiki/w/Relics).
- Hollow Heart entre 4 e 5 tilesets ao norte; Pummarola 5 ao sul. [Wiki, Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest). As dimensões em unidades do mundo não foram confirmadas; não foram adicionadas posições arbitrárias desses itens.
- Mad Forest Normal aplica multiplicador de movimento 1,1. [Wiki, Move Speed](https://vampire.survivors.wiki/w/Move_Speed). A velocidade absoluta efetiva do simulador continua 120 unidades/s, provisória; não foi alterada nesta atualização.
- Coordenadas do mercador (360, 0), raio de chegada 16: escolhas de bancada, NÃO extraídas do jogo. Ajustável por `--merchant-x`. Sem obstáculo, chegada ao raio de 16 em 172 ticks (2,8667 s); centro em 180 ticks (3 s). Não são previsões da distância real.

## Teste Windows

Na raiz do projeto:

```powershell
& '..\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/mad_forest_reference.json
```

Segure D (ou seta direita) a partir do início. O marcador aparece na borda até entrar na câmera. O HUD registra o primeiro instante em que o centro do jogador entra no raio do marcador. R reinicia a medição. `--merchant-x 480` altera a distância provisória; `--no-merchant` oculta a referência. Nenhum dos parâmetros altera o motor headless.

## Coleta no original

Use Antonio, Mad Forest Normal, sem Wings, bônus de MoveSpeed, ovos ou Arcana que alterem a velocidade. Se o mercador estiver desbloqueado, segure direita a partir do início, sem comprar nada. Grave desde o primeiro quadro de movimento até abrir a loja. Registre tempo ativo de jogo (exclua pausas/menus), versão, resolução e zoom; anote se houve desvio ou bloqueio. Repita três vezes. Se não houver mercador, procure o Hollow Heart caminhando ao norte.

Para calibrar a velocidade e a escala separadamente, registre também a translação de elementos imóveis do chão em pixels durante um intervalo conhecido ou a largura/altura de um tileset repetido, juntamente com o tempo para percorrê-lo. Compare em larguras/alturas de tela ou tamanho de personagem, controlando zoom. Um único tempo de percurso só identifica a razão distância/velocidade; ajustar a posição para reproduzir o tempo não comprova a velocidade. A interação real do mercador também pode ocorrer a uma distância diferente do raio provisório.

## Verificação

154 testes aprovados e 3 ignorados (Pygame ausente no ambiente de revisão). Teste headless da marcha à direita reproduziu 360 unidades em 3 s e a chegada ao raio em 172 ticks. A apresentação gráfica não foi executada neste ambiente.
