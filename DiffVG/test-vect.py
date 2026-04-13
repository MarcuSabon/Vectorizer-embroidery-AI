import pydiffvg
import torch
import skimage.io
import numpy as np
import os
import argparse
import sys

# --- CONFIGURATION FORCEE CPU ---
# On ignore le GPU pour garantir la stabilité maximale
pydiffvg.set_use_gpu(False)
device = torch.device('cpu')

print("ℹ️ Mode CPU activé (Stabilité de recherche)")

def vectorize(target_image_path, num_paths=100, iterations=250, output_name="resultat"):
    """
    Transforme une image pixelisée en tracés vectoriels optimisés pour la broderie (Version CPU).
    """
    if not os.path.exists(target_image_path):
        print(f"❌ Erreur : Le fichier '{target_image_path}' est introuvable.")
        sys.exit(1)

    # 1. Chargement et préparation de l'image cible
    print(f"📖 Chargement de l'image : {target_image_path}")
    target_img = skimage.io.imread(target_image_path)
    
    # Normalisation et gestion du canal Alpha
    if len(target_img.shape) == 2:
        target_img = np.stack([target_img]*3 + [np.ones_like(target_img)*255], axis=-1)
    elif target_img.shape[2] == 3:
        target_img = np.concatenate([target_img, np.ones((target_img.shape[0], target_img.shape[1], 1), dtype=target_img.dtype) * 255], axis=2)
    
    target_np = target_img.astype(np.float32) / 255.0
    target_torch = torch.from_numpy(target_np).permute(2, 0, 1).unsqueeze(0).to(device)

    h, w = target_torch.shape[2], target_torch.shape[3]

    # 2. Initialisation des tracés
    shapes = []
    shape_groups = []
    
    print(f"🎨 Initialisation de {num_paths} chemins sur CPU...")
    
    for i in range(num_paths):
        num_segments = 2
        num_control_points = torch.zeros(num_segments, dtype=torch.int32)
        
        # Positionnement aléatoire
        points = torch.rand((num_segments * 3 + 1, 2))
        points[:, 0] *= w
        points[:, 1] *= h
        
        # Initialisation de la couleur sous le point de départ
        start_x = int(torch.clamp(points[0, 0], 0, w - 1))
        start_y = int(torch.clamp(points[0, 1], 0, h - 1))
        pixel_color = target_np[start_y, start_x, :]
        
        path = pydiffvg.Path(num_control_points=num_control_points,
                             points=points, 
                             is_closed=False,
                             stroke_width=torch.tensor(2.0))
        shapes.append(path)
        
        path_group = pydiffvg.ShapeGroup(
            shape_ids=torch.tensor([len(shapes) - 1]),
            fill_color=None,
            stroke_color=torch.tensor(pixel_color)
        )
        shape_groups.append(path_group)

    # Paramètres à optimiser (Positions + Couleurs)
    for path in shapes:
        path.points.requires_grad = True
    for group in shape_groups:
        group.stroke_color.requires_grad = True

    optimizer = torch.optim.Adam(
        [path.points for path in shapes] + [group.stroke_color for group in shape_groups], 
        lr=1.0
    )

    # 3. Boucle d'optimisation
    print(f"🚀 Optimisation en cours ({iterations} étapes)...")
    render = pydiffvg.RenderFunction.apply
    
    for t in range(iterations + 1):
        optimizer.zero_grad()
        
        scene_args = pydiffvg.RenderFunction.serialize_scene(w, h, shapes, shape_groups)
        cur_img = render(w, h, 2, 2, 0, None, *scene_args)
        cur_img = cur_img.permute(2, 0, 1).unsqueeze(0)
        
        # Calcul de la perte visuelle
        loss = torch.pow(cur_img - target_torch, 2).mean()
        
        loss.backward()
        optimizer.step()

        # Contraintes de couleurs
        with torch.no_grad():
            for group in shape_groups:
                group.stroke_color.clamp_(0.0, 1.0)

        if t % 50 == 0:
            print(f"  🔹 Étape {t:04d} | Perte : {loss.item():.6f}")

    # 4. Sauvegardes
    pydiffvg.save_svg(f'{output_name}.svg', w, h, shapes, shape_groups)
    pydiffvg.imwrite(cur_img[0].permute(1, 2, 0).detach().cpu(), f'{output_name}.png', gamma=1.0)
    
    print(f"\n✅ Terminé ! Fichiers '{output_name}.png' et '{output_name}.svg' créés.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Image source (PNG/JPG)")
    parser.add_argument("--paths", type=int, default=100, help="Nombre de chemins")
    parser.add_argument("--iter", type=int, default=250, help="Nombre d'itérations")
    parser.add_argument("--out", default="resultat_broderie", help="Nom de sortie")
    
    args = parser.parse_args()
    vectorize(args.image, num_paths=args.paths, iterations=args.iter, output_name=args.out)