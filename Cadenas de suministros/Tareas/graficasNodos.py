from nodo import Nodo
import matplotlib.pyplot as plt
import networkx as nx


def graficar_proyecto(nodos: list[Nodo], titulo: str = "Grafo del Proyecto", guardar_archivo: bool = True):
    """
    Grafica el proyecto usando networkx y matplotlib con layout jerárquico por capas
    """
    # Configurar backend para entornos sin GUI
    import matplotlib
    matplotlib.use('Agg')  # Backend no interactivo
    
    # Crear grafo dirigido
    G = nx.DiGraph()
    
    # Agregar nodos
    for nodo in nodos:
        G.add_node(nodo.id, tiempo=nodo.tiempo, inicial=nodo.es_inicial_flag, final=nodo.es_final_flag)
    
    # Agregar aristas
    for nodo in nodos:
        for subsecuente in nodo.subsecuentes:
            G.add_edge(nodo.id, subsecuente.id)
    
    # **ALGORITMO DE CAPAS POR PRECEDENCIA**
    def calcular_capas(nodos):
        """
        Calcula la capa de cada nodo basado en su distancia desde los nodos iniciales
        """
        capas = {}
        nodos_por_capa = {}
        
        # Capa 0: Nodos iniciales
        nodos_iniciales = [n for n in nodos if n.es_inicial_flag]
        for nodo in nodos_iniciales:
            capas[nodo.id] = 0
        
        # Calcular capas usando BFS desde nodos iniciales
        cola = [(nodo, 0) for nodo in nodos_iniciales]
        visitados = set(n.id for n in nodos_iniciales)
        
        while cola:
            nodo_actual, capa_actual = cola.pop(0)
            
            for sucesor in nodo_actual.subsecuentes:
                # Solo asignar capa si no ha sido visitado o si encontramos una capa mayor
                nueva_capa = capa_actual + 1
                
                if sucesor.id not in capas or capas[sucesor.id] < nueva_capa:
                    capas[sucesor.id] = nueva_capa
                
                if sucesor.id not in visitados:
                    cola.append((sucesor, nueva_capa))
                    visitados.add(sucesor.id)
        
        # Organizar nodos por capa
        max_capa = max(capas.values()) if capas else 0
        for capa in range(max_capa + 1):
            nodos_por_capa[capa] = []
        
        for nodo in nodos:
            if nodo.id in capas:
                nodos_por_capa[capas[nodo.id]].append(nodo)
            else:
                # Nodos sin conexión van a la última capa
                nodos_por_capa[max_capa].append(nodo)
        
        return capas, nodos_por_capa, max_capa
    
    # Calcular las capas
    capas, nodos_por_capa, max_capa = calcular_capas(nodos)
    
    # **POSICIONAMIENTO POR CAPAS**
    pos = {}
    espacio_entre_capas = 3  # Distancia horizontal entre capas
    
    for capa_num in range(max_capa + 1):
        nodos_en_capa = nodos_por_capa[capa_num]
        x_pos = capa_num * espacio_entre_capas
        
        # Distribuir nodos verticalmente en la capa
        if len(nodos_en_capa) == 1:
            y_positions = [0]
        else:
            # Espaciar uniformemente alrededor del centro
            altura_total = (len(nodos_en_capa) - 1) * 2
            y_positions = [i * 2 - altura_total/2 for i in range(len(nodos_en_capa))]
        
        for i, nodo in enumerate(nodos_en_capa):
            pos[nodo.id] = (x_pos, y_positions[i])
    
    # **COLORES POR CAPA Y TIPO**
    colores_nodos = []
    for nodo in nodos:
        if nodo.es_inicial_flag:
            colores_nodos.append('lightgreen')  # Verde para iniciales
        elif nodo.es_final_flag:
            colores_nodos.append('lightcoral')  # Rojo para finales
        else:
            # Gradiente de azul para nodos intermedios según la capa
            capa_nodo = capas.get(nodo.id, max_capa)
            intensidad = 0.3 + (0.7 * capa_nodo / max(1, max_capa))  # De azul claro a azul oscuro
            colores_nodos.append(plt.cm.Blues(intensidad))
    
    # Crear figura adaptada al número de capas
    ancho_figura = max(12, (max_capa + 1) * 4)
    plt.figure(figsize=(ancho_figura, 10))
    
    # Dibujar nodos con tamaños diferentes según la capa
    tamaños_nodos = []
    for nodo in nodos:
        if nodo.es_inicial_flag or nodo.es_final_flag:
            tamaños_nodos.append(1400)  # Nodos iniciales y finales más grandes
        else:
            tamaños_nodos.append(1000)  # Nodos intermedios
    
    nx.draw_networkx_nodes(G, pos, node_color=colores_nodos, 
                          node_size=tamaños_nodos, alpha=0.8)
    
    # Dibujar aristas con curvas para mejor visualización
    nx.draw_networkx_edges(G, pos, edge_color='gray', 
                          arrows=True, arrowsize=20, arrowstyle='->', 
                          connectionstyle="arc3,rad=0.05", alpha=0.6, width=1.5)
    
    # Etiquetas de nodos (ID + tiempo)
    labels = {}
    for nodo in nodos:
        labels[nodo.id] = f"{nodo.id}\n(t={nodo.tiempo})"
    
    nx.draw_networkx_labels(G, pos, labels, font_size=9, font_weight='bold')
    
    # **LÍNEAS DE SEPARACIÓN ENTRE CAPAS**
    for capa in range(1, max_capa + 1):
        x_linea = (capa - 0.5) * espacio_entre_capas
        plt.axvline(x=x_linea, color='lightgray', linestyle='--', alpha=0.3)
    
    # **ETIQUETAS DE CAPAS**
    for capa_num in range(max_capa + 1):
        x_pos = capa_num * espacio_entre_capas
        
        # Determinar el tipo de capa
        nodos_en_capa = nodos_por_capa[capa_num]
        tipos_en_capa = set()
        
        for nodo in nodos_en_capa:
            if nodo.es_inicial_flag:
                tipos_en_capa.add('INICIAL')
            elif nodo.es_final_flag:
                tipos_en_capa.add('FINAL')
            else:
                tipos_en_capa.add('INTERMEDIA')
        
        # Crear etiqueta de capa
        if 'INICIAL' in tipos_en_capa:
            etiqueta = f"CAPA {capa_num}\nINICIAL"
            color = 'darkgreen'
        elif 'FINAL' in tipos_en_capa:
            etiqueta = f"CAPA {capa_num}\nFINAL"  
            color = 'darkred'
        else:
            etiqueta = f"CAPA {capa_num}\nINTERMEDIA"
            color = 'darkblue'
        
        # Posición de la etiqueta
        y_max = max([pos[n.id][1] for n in nodos_en_capa]) if nodos_en_capa else 0
        plt.text(x_pos, y_max + 2, etiqueta, ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color=color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    # Configurar plot
    plt.title(titulo, fontsize=16, fontweight='bold', pad=30)
    plt.axis('off')
    
    # Agregar leyenda mejorada
    from matplotlib.patches import Patch
    leyenda = [
        Patch(facecolor='lightgreen', label='Tareas Iniciales (Capa 0)'),
        Patch(facecolor='lightblue', label='Tareas Intermedias (Capas 1-N)'),
        Patch(facecolor='lightcoral', label='Tareas Finales (Última Capa)')
    ]
    plt.legend(handles=leyenda, loc='upper right')
    
    # Información detallada del proyecto
    info_capas = f"Capas: {max_capa + 1} | "
    for capa in range(max_capa + 1):
        info_capas += f"C{capa}: {len(nodos_por_capa[capa])} | "
    
    plt.figtext(0.02, 0.02, 
                f"Total tareas: {len(nodos)} | {info_capas[:-3]}",
                fontsize=10, style='italic')
    
    # **INFORMACIÓN DE PRECEDENCIA EN CONSOLA**
    print(f"\n📊 ANÁLISIS DE CAPAS POR PRECEDENCIA:")
    print("=" * 50)
    for capa in range(max_capa + 1):
        nodos_en_capa = nodos_por_capa[capa]
        ids = [n.id for n in nodos_en_capa]
        print(f"Capa {capa}: {len(nodos_en_capa)} nodos - IDs: {ids}")
    
    plt.tight_layout()
    
    if guardar_archivo:
        nombre_archivo = 'grafo_proyecto_capas.png'
        plt.savefig(nombre_archivo, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"\n📊 Gráfico por capas guardado como: {nombre_archivo}")
    
    # Intentar mostrar el gráfico
    try:
        plt.show()
    except:
        print("💡 Nota: El gráfico se ha guardado como imagen")
    
    plt.close()