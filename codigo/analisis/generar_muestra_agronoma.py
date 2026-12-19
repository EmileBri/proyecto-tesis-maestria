import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(PROJECT_ROOT / 'datos/auxiliares/resenas_agronomia.csv')

prod = {
44071:"Scotts Turf Builder — mezcla sol y sombra con fertilizante",
48170:"Scotts Turf Builder Rapid Grass — mezcla festuca alta",
53836:"Scotts Turf Builder — mezcla Blue tolerante al calor (festuca alta)",
39124:"Penncross agrostis rastrera (bentgrass), 2.3 kg",
40642:"Scotts Turf Builder — mezcla sombra densa (festuca alta)",
3033:"PlotSpike mezcla de trébol, 4.5 kg",
21398:"X-Seed Moisture Boost — pasto bermuda, 1.4 kg",
40975:"Scotts Turf Builder — mezcla Blue tolerante al calor (festuca alta)",
23797:"Semillas de pasto de trigo (wheatgrass), sin transgénicos",
42910:"Pennington The Rebels — mezcla festuca alta, 1.4 kg",
44744:"Scotts Turf Builder — mezcla resiembra de otoño",
47799:"Outsidepride Buffalo — estación cálida, tolerante a sequía",
24712:"TifBlair pasto centipede, 0.45 kg (directo de granja)",
7950:"Outsidepride Muhlenbergia capillaris (Pink Muhly), pasto ornamental",
57728:"Pasto para gato (avena dulce), 0.45 kg (~3000 semillas)",
42776:"Semillas zoysia tenuifolia — césped sin podar, 57 g",
11093:"Semilla de trébol blanco Eretz — cultivada en Oregón",
41646:"Pennington Smart Seed — mezcla sombra densa, 1.4 kg",
17655:"Scotts Turf Builder — mezcla Blue tolerante al calor (festuca alta)",
34944:"Scotts Turf Builder — mezcla ballico perenne (tráfico alto)",
20562:"Jonathan Green Fast Grow — estación fría, 11.3 kg",
39439:"Scotts EZ Seed Patch & Repair — sol y sombra",
21417:"Pennington Smart Seed — sol y sombra, 3.2 kg",
19617:"Pennington ballico anual, resiembra de pastos de estación cálida, 4.5 kg",
21634:"Pennington Smart Seed — mezcla Noreste, 3.2 kg",
34488:"Semillas de pasto para gato Ivan's — orgánicas (paquete 300)",
22011:"Mountain View Horizon — mezcla cultivo de cobertura, 1.4 kg",
23630:"Festuca alta Kentucky 31 (cultivada en Oregón), 2.3 kg",
20903:"Jonathan Green Black Beauty Original — estación fría",
37287:"Scotts Turf Builder — mezcla sol y sombra con fertilizante",
42774:"Festuca alta Kentucky 31 (cultivada en Oregón), 2.3 kg",
49876:"Hydro Mousse césped líquido — mezcla pasto bermuda",
33908:"Scotts Turf Builder — mezcla sombra densa",
51448:"Outsidepride Miscanthus (pasto plateado chino) ornamental",
34852:"Scotts Turf Builder — mezcla Blue tolerante al calor (festuca alta)",
36528:"Canada Green semilla de pasto, bolsa 2.7 kg",
}

tr = {
44071:"La recibí el 18/11/2022. La sembré en enero, febrero y marzo de 2023. No germinó. ¡Todo mi esfuerzo fue en vano! Ayer tuve que llamar al servicio al cliente de Amazon para que me devolvieran mi dinero.",
48170:"La usé para resembrar mi césped en primavera y sin mejora. En las zonas peladas creció zacate cangrejo (crabgrass) en vez de germinar la semilla de pasto, a pesar de riegos regulares.",
53836:"Mi jardín es casi todo sombra durante el día, era muy difícil cultivar pasto bermuda. Así que renté un motocultor y removí todo el césped. Antes de sembrar esparcí el iniciador Scotts y un preventor de maleza y zacate cangrejo. Solo 6 días después, con temperaturas de 24 °C o más y regando dos veces al día, todo mi jardín tiene de 2.5 a 5 cm de crecimiento y siguen saliendo brotes.",
39124:"No creció tan tupido como pensé, pero estuvo bien. Vivo en Arizona y el suelo es algo alcalino. La agrostis (bent grass) prefiere un pH entre 5 y 7, así que disuelvo sulfato de amonio en un aspersor de manguera y rocío el pasto... lo mantiene verde.",
40642:"Sembré este pasto de sombra en la parte sombreada de mi césped. Creció muy irregular. En las partes soleadas usé ballico perenne y pasto azul de Kentucky (Kentucky bluegrass) de Scotts y salieron a todo lo que da.",
3033:"Sí salió rápido. Mi única queja fue la cantidad de achicoria. Esperaba que apareciera más trébol... y el crecimiento fue muy leñoso, creo que principalmente por la achicoria... pero si quieres sembrar un potrero y tenerlo cubierto, esto lo logra.",
21398:"Claramente necesita un clima tropical para prosperar. Solo tuve una tasa de germinación del 3 % con estas semillas durante un verano de calor, humedad y precipitación récord en el centro de Illinois. Sabía que no sobrevivirían el invierno, pero esperaba una germinación más alta en nuestro verano tan caluroso. Puede que el producto no tenga la culpa, quizá sea mi ubicación. No lo recomiendo al norte de Texas.",
40975:"Nada de pasto para mí. El recubrimiento nitrogenado agrega peso sin mejorar la germinación. Al mismo tiempo compré una bolsa de semilla de trébol rojo sin recubrir de otra empresa. Obtuve el doble de semilla por el mismo peso con el producto sin recubrir (que sí germinó) y no brotó ni una sola hoja de pasto con el recubierto, a pesar del riego constante y sus aditivos. Al menos mi trébol salió tupido. Ay.",
23797:"Germina un poco más lento que el pasto de avena que usaba antes, pero es más económico.",
42910:"El pasto germinó y arrancó sin problema. Por ahora estoy contento con el nuevo pasto. Quiero ver cómo le pega el calor del verano. Solo el tiempo lo dirá.",
44744:"Sembré a finales de septiembre de 2015 y el pasto germinó a mediados de octubre de 2015 y sobrevivió el invierno. Estamos en marzo de 2016 y el pasto sigue verde y bien nutrido. ¡Excelente para zonas peladas y pasto difícil de cultivar! Lo sembré en una zona de sol pleno del jardín delantero.",
47799:"Gratamente sorprendido de lo rápido que germinan estas semillas y brota el pasto. Esto es el Texas caluroso en pleno verano. Solo podemos regar el césped dos veces por semana. Aun así estas semillas germinaron y están dando un césped hermoso. ¡Muy buen producto!",
24712:"Periodo de germinación largo para un producto de sol pleno. Mantener una capa de tierra de Carolina del Norte de 0.6 a 1.3 cm húmeda durante 14 días a pleno sol raya en lo ridículo. La próxima vez mejor pondremos parches de tepe (pasto en rollo).",
7950:"A las 2 semanas, excelente tasa de germinación. Sembré directo en una mezcla de fibra de coco, humus de lombriz y perlita (3 partes iguales, mi sustrato de siempre), 24 °C, 55 % de humedad relativa, 18 horas al día bajo una Spider Farmer SF600, agua con pH 6.2.",
57728:"Tasa de germinación muy pobre, con mucho moho en las macetas. Germiné un puñado en una toalla de papel húmeda y vi que menos del 50 % produjo brotes. Además, aparecieron BICHOS en mi tierra después de sembrarlas. Entré a las reseñas y vi otros reportes de insectos y gusanos. ¡GUÁCALA!",
42776:"Este vendedor no tiene semillas de zoysia tenuifolia y te enviará zoysia zenith, muy diferente de la tenuifolia, así que tenlo en cuenta. Sembré la zenith porque me enteré de que a la tenuifolia no le gusta el frío. Actualizaré cuando crezca mi pasto.",
11093:"Hay más trébol amarillo que blanco. No se ve bien y crece muy irregular.",
41646:"Ya no es la mezcla de sombra densa de años anteriores. Ahora es lo mismo que la festuca Rebel, que no me gustó, y de hecho compré esta para rehacer la Rebel que puse en primavera. Qué mala onda. La voy a devolver.",
17655:"Funciona más o menos. Seguí las instrucciones al pie de la letra y como la mitad de la semilla germinó. La próxima vez compraré festuca alta mucho más barata.",
34944:"Solo como el 50 % echó raíz. Comparado con la marca Fairway que compré, la germinación y el crecimiento no se comparan.",
20562:"Sin duda de crecimiento rápido. La sembré a mediados de otoño y he quedado muy contento. El pasto salió rápido y parece bastante establecido después de un mes más o menos. Se sembró en media sombra y los resultados han sido excelentes.",
39439:"Fotos de antes y después con 3 semanas de diferencia. Las fotos posteriores se tomaron justo después de la primera poda.",
21417:"Ya había usado esta semilla antes y decidí que esta temporada aplicaría la misma y ¡WOW!, tal como recordaba lo rápida y buena que es. Aireé el suelo con un motocultor de mano, la eché en mi esparcidora manual, puse un poco de paja para siembra y ¡pum, ya tenemos pasto! Ha estado entre 18 y 21 °C... lloviznas ligeras durante el periodo pero sin duda ¡buena semilla!",
19617:"Excelente germinación, solo mezclando con una bolsa de tierra en la carretilla y esparciendo sobre suelo pelado. Me tomó un mes ver salir las hojas de pasto, pero una vez que empezó salió por todos lados. Algunas zonas mueren antes en primavera, otras (sombreadas) aguantan hasta el verano.",
21634:"Vino muy tupido. Tasa de germinación mucho más alta que la que he visto con otras mezclas.",
34488:"He pedido varios paquetes de semillas de esta empresa y todos germinaron muy bien. Pero por alguna razón obtuve 0 % de germinación con esta hierba gatera (catnip).",
22011:"Germinación pobre, nunca debí comprar el producto según las reseñas. Llevo años usando mezclas después de mi cosecha y esta es por mucho la peor germinación.",
23630:"Tuve aproximadamente 40 % de germinación. Las demás semillas no prendieron. Regué la semilla con regularidad y los resultados fueron decepcionantes. Puede que funcione bien para arreglar parches, sobre todo en zonas de sombra. Si piensas sembrar una sección entera, mejor busca en otro lado.",
20903:"Esta semilla de pasto está apenas pasable, no toda germinó y dejó muchas zonas irregulares que tendré que resembrar.",
37287:"He estado usando esta semilla para resiembra y me han gustado los resultados durante los últimos tres años.",
42774:"La bolsa se rasgó feo al abrirla y la semilla no venía recubierta.",
49876:"No funcionó como se anuncia. Las semillas no venían recubiertas. Solo charcos aleatorios de líquido azul....",
33908:"No más del 10 % de las semillas germinó. La sembré y cuidé igual que la mezcla de sombra densa Vigoro, que tuvo 90 % de germinación.",
51448:"Pues la germinación fue un fracaso total. Lo intenté afuera con un sistema de aspersión. Estoy seguro de que había unas 250 semillas, pero al ser tan chicas quizá lo mejor es comprarlas ya germinadas por un profesional.",
34852:"18 días y nada de germinación. Ya había usado esta semilla antes. Es posible que la semilla estuviera vieja. No revisé el código de fecha.",
36528:"Puse alrededor de 0.45 kg hace 2 semanas. Ha llovido bastante (casi cada tercer día). No veo ninguna señal de germinación. Muy decepcionado por ahora.",
}

orden = [44071,48170,53836,39124,40642,3033,21398,40975,23797,42910,44744,47799,24712,7950,57728,42776,11093,41646,17655,34944,20562,39439,21417,19617,21634,34488,22011,23630,20903,37287,42774,49876,33908,51448,34852,36528]

rows=[]
for i in orden:
    r=df.loc[i]
    rows.append({'id':i,'producto':prod[i],'estrellas':int(pd.to_numeric(r['rating'])),
                 'reseña':tr[i],'sentimiento_agrónoma':'','por_qué_señal_de_dominio':''})
out=pd.DataFrame(rows)
assert len(out)==36 and out['id'].is_unique and set(prod)==set(tr)==set(orden)
out.to_csv(PROJECT_ROOT / 'datos/auxiliares/muestra_agronoma.csv', index=False)
print("OK",len(out),"| ids reales | producto ES | métrico | reseñas ES difíciles")
print("dist estrellas:",out['estrellas'].value_counts().sort_index().to_dict())
