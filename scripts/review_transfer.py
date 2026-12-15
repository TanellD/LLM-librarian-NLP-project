"""Learn passage-level feedback from other tasks only, using earlier requests."""
import numpy as np


def features(pools,logits,lexical):
    scores = np.asarray(logits,dtype=float)
    assert scores.shape==(len(pools),20) and np.isfinite(scores).all()
    assert len(lexical)==len(pools)
    rank = np.broadcast_to(np.arange(1,21),scores.shape)
    mini_rank = (-scores).argsort(axis=1,kind="stable").argsort(axis=1)+1
    second = np.partition(scores,-2,axis=1)[:,[-2]]
    gap = scores-np.where(mini_rank==1,second,scores.max(axis=1,keepdims=True))
    overlap = np.array([[x in q for x in p] for p,q in zip(pools,lexical,strict=True)])
    return np.stack([np.log(rank),1/rank,np.log(mini_rank),1/mini_rank,
                     scores,gap,overlap],axis=-1)


def predict(x,y,test):
    """L2-penalized logistic regression with an unpenalized intercept."""
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale<1e-8] = 1
    def design(a):
        return np.column_stack((np.ones(len(a)),(a-center)/scale))
    def sigmoid(z):
        return 1/(1+np.exp(-np.clip(z,-40,40)))
    z = design(x)
    penalty = np.eye(z.shape[1])
    penalty[0,0] = 0
    beta = np.zeros(z.shape[1])
    for _ in range(40):
        p = sigmoid(z@beta)
        h = z.T@(z*(p*(1-p))[:,None])+penalty
        step = np.linalg.solve(h,z.T@(p-y)+penalty@beta)
        beta -= step
        if np.max(abs(step))<1e-9:
            break
    else:
        raise ArithmeticError("Logistic regression failed to converge")
    return sigmoid(design(test)@beta)


def transfer(data,held):
    train = [d for d in data if d!=held]
    x = np.concatenate([data[d][0] for d in train]).reshape(-1,7)
    y = np.concatenate([data[d][1] for d in train]).reshape(-1)
    test,_,pools = data[held]
    policies = {}
    for name,width in (("rank",2),("learned",7)):
        prob = predict(x[:,:width],y,test.reshape(-1,7)[:,:width]).reshape(-1,20)
        for t in (30,40,50,60):
            policies[f"{name}_{t}"] = [
                p[int(v.argmax())] if v.max()>=t/100 else None
                for p,v in zip(pools,prob,strict=True)]
    return policies
