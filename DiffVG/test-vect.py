import pydiffvg
import torch
import skimage.io
import numpy as np
import os

# 1. Configuration de l'appareil (CPU pour la stabilité)
pydiffvg.set_use_gpu(False)
device = torch.device('cpu')

def vectorize(target_image_path, num_paths=50, iterations=200):
    # 2. Chargement de l'image cible
    if not os.path.exists(target_image_path):
        print(f"Erreur : Le fichier {target_image_path} n'existe pas.")
        # Génération d'une image de secours (un simple cercle pixelisé)
        target = np.zeros((128, 128, 4), dtype=np.float32)
        rr, cc = np.indices((128, 128))
        mask = (rr - 64)**2 + (cc - 64)**2 < 40**2
        target[mask] = [0.2, 0.7, 0.2, 1.0] # Vert
        target_img_torch = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(device)
    else:
        # Chargement et normalisation (0 à 1)
        target = skimage.io.imread(target_image_path)
        if target.shape[2] == 3: # Ajout de l'alpha si manquant
            target = np.concatenate([target, np.ones((target.shape[0], target.shape[1], 1), dtype=target.dtype) * 255], axis=2)
        target = target.astype(np.float32) / 255.0
        target_img_torch = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(device)

    canvas_height, canvas_width = target_img_torch.shape[2], target_img_torch.shape[3]

    # 3. Initialisation des tracés (Paths) aléatoires
    shapes = []
    shape_groups = []
    for i in range(num_paths):
        # On crée des petits segments au hasard sur l'image
        num_segments = 2
        num_control_points = torch.zeros(num_segments, dtype=torch.int32)
        points = torch.rand((num_segments * 3 + 1, 2))
        points[:, 0] *= canvas_width
        points[:, 1] *= canvas_height
        
        path = pydiffvg.Path(num_control_points=num_control_points,
                             points=points, is_closed=False,
                             stroke_width=torch.tensor(2.0))
        shapes.append(path)
        
        # Couleur aléatoire pour débuter
        path_group = pydiffvg.ShapeGroup(shape_ids=torch.tensor([len(shapes) - 1]),
                                         fill_color=None,
                                         stroke_color=torch.tensor([np.random.rand(), np.random.rand(), np.random.rand(), 1.0]))
        shape_groups.append(path_group)

    # 4. Paramètres à optimiser
    for path in shapes:
        path.points.requires_grad = True
    for group in shape_groups:
        group.stroke_color.requires_grad = True

    optimizer = torch.optim.Adam([path.points for path in shapes] + [group.stroke_color for group in shape_groups], lr=1.0)

    # 5. Boucle d'optimisation
    print(f"Lancement de la vectorisation sur {iterations} itérations...")
    render = pydiffvg.RenderFunction.apply
    
    for t in range(iterations):
        optimizer.zero_grad()
        
        scene_args = pydiffvg.RenderFunction.serialize_scene(
            canvas_width, canvas_height, shapes, shape_groups
        )
        
        # Rendu de la scène vectorielle actuelle
        cur_img = render(canvas_width, canvas_height, 2, 2, 0, None, *scene_args)
        cur_img = cur_img.permute(2, 0, 1).unsqueeze(0)
        
        # Perte : Différence de pixels (MSE)
        loss = torch.pow(cur_img - target_img_torch, 2).mean()
        
        loss.backward()
        optimizer.step()

        if t % 50 == 0:
            print(f"Itération {t:03d} | Perte : {loss.item():.6f}")
            # Sauvegarde intermédiaire pour voir la progression
            pydiffvg.imwrite(cur_img[0].permute(1, 2, 0).detach().cpu(), f'etape_{t}.png', gamma=1.0)

    # 6. Sauvegarde finale et export SVG
    pydiffvg.save_svg('resultat_final.svg', canvas_width, canvas_height, shapes, shape_groups)
    pydiffvg.imwrite(cur_img[0].permute(1, 2, 0).detach().cpu(), 'resultat_pixel.png', gamma=1.0)
    print("\nVectorisation terminée.")
    print("- Image finale : resultat_pixel.png")
    print("- Fichier SVG : resultat_final.svg")

if __name__ == "__main__":
    # Remplace 'mon_image.png' par le chemin de ton image pixelisée
    vectorize('mon_image.png', num_paths=40, iterations=200)